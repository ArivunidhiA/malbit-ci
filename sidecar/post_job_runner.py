#!/usr/bin/env python3
"""Run one cancellable post-session job in an isolated local process."""

from __future__ import annotations

import codecs
import contextlib
import errno
import hashlib
import json
import os
from startup_context import get_startup_context
import re
import stat
import sys
import concurrent.futures
import threading
import time
import traceback
import uuid
from pathlib import Path

from malbit_config import get_config, translation_engine

# Embedded Windows ._pth and isolated CLI starts omit this script directory.
# Admit only this scheduler-selected sibling generation, never PYTHONPATH/CWD.
if (_sibling_root := str(Path(__file__).resolve().parent)) not in sys.path:
    sys.path.insert(0, _sibling_root)

if os.name == "nt":  # folder handles, owner-only checks; see that module
    import windows_capture_os as os

from network_observer import install_local_only_runtime

if __name__ == "__main__":
    install_local_only_runtime()

import asr_lineage
import session_lifecycle
from authoritative_result import DB_NAME as AUTHORITATIVE_RESULT_DB
from archive_audio import (
    FINALIZE_PAD_SECONDS,
    FINALIZE_SAMPLE_RATE,
    channel_audio_path as _channel_audio_path,
    load_audio_slice as _load_audio_slice,  # noqa: F401 - used by vad_recovery
)

DIARIZATION_SAMPLE_RATE = 16_000
DIARIZATION_WINDOW_SECONDS = 45
DIARIZATION_OVERLAP_SECONDS = 5
# Recovery rows are normally <=30 seconds. Keep a generous finite ceiling so
# a forged bound cannot allocate an entire multi-hour recording in RAM.
FINALIZE_SNAPSHOT_MAX_SECONDS = 5 * 60
# Rebuild the aligned Stage-1 history before decoding the first pending frame.
FINALIZE_ECHO_HISTORY_SAMPLES = 40_000
# sysexits.h EX_TEMPFAIL: the scheduler recognizes this exact child outcome
# and keeps summary work deferred instead of converting a safe stale-source
# rejection into a permanent failure.
SUMMARY_RETRYABLE_EXIT_CODE = 75
# A second exact outcome for a redundant/manual runner that discovers the
# session no longer promises summary work.  The scheduler returns quietly and
# never rewrites complete/disabled state.
SUMMARY_NOT_ELIGIBLE_EXIT_CODE = 76
DIARIZATION_PUBLICATION_CORRUPT_EXIT_CODE = 77
FINALIZE_TRANSLATION_COOLDOWN_EXIT_CODE = 78
SUMMARY_EMPTY_RECORDING_EXIT_CODE = 79
OPEN_ITEMS_CONSISTENCY_RUNS = 2
OPEN_ITEMS_RUNTIME_LIMIT_SECONDS = 900
OPEN_ITEMS_SOURCE_LIMITS = {
    "session.json": 4 * 1024 * 1024,
    "decisions.jsonl": 64 * 1024 * 1024,
    "utterances.jsonl": 256 * 1024 * 1024,
    "transcript.txt": 256 * 1024 * 1024,
    "transcript_archive.txt": 256 * 1024 * 1024,
    "archive_manifest.json": 256 * 1024 * 1024,
}
DIARIZATION_SOURCE_LIMITS = {
    "session.json": 4 * 1024 * 1024,
    "utterances.jsonl": 256 * 1024 * 1024,
    "transcript.txt": 256 * 1024 * 1024,
    "name_observations.jsonl": 64 * 1024 * 1024,
    # 18 hours of mono 16-kHz int16 PCM is ~2.1 GiB.  The ceiling is finite
    # so a replaced/corrupt source cannot fill the temp volume while the
    # snapshot lease is held, while remaining above the supported meeting
    # duration.
    "audio": 18 * 60 * 60 * DIARIZATION_SAMPLE_RATE * 2,
}
DIARIZATION_PROJECTION_LIMITS = {
    "diarization.txt": 64 * 1024 * 1024,
    "transcript.txt": DIARIZATION_SOURCE_LIMITS["transcript.txt"],
    "utterances.jsonl": DIARIZATION_SOURCE_LIMITS["utterances.jsonl"],
    "session.json": DIARIZATION_SOURCE_LIMITS["session.json"],
    "intent.json": 4 * 1024 * 1024,
    "archive_manifest.json": 256 * 1024 * 1024,
}
DIARIZATION_TRANSACTION_DIR = ".diarization-publication-v1"
DIARIZATION_TRANSACTION_INTENT = "intent.json"
DIARIZATION_QUARANTINE_DIR = ".diarization-publication-corrupt-v1"
DIARIZATION_ORPHAN_SCAN_LIMIT = 32
DIARIZATION_WORK_MEMBER_LIMIT = 16
_DIARIZATION_WORK_NAME = re.compile(r"\.diarization-work-[0-9a-f]{32}\Z")
ARCHIVE_TRANSACTION_DIR = ".archive-publication-v1"
ARCHIVE_TRANSACTION_INTENT = "intent.json"
ARCHIVE_QUARANTINE_DIR = ".archive-publication-corrupt-v1"
ARCHIVE_WORK_MEMBER_LIMIT = 20
_ARCHIVE_WORK_NAME = re.compile(r"\.archive-work-[0-9a-f]{32}\Z")
ARCHIVE_SOURCE_LIMITS = {
    "session.json": 4 * 1024 * 1024,
    "utterances.jsonl": 256 * 1024 * 1024,
    "transcript.txt": 256 * 1024 * 1024,
    "diarization.txt": 64 * 1024 * 1024,
    "asr_drops.jsonl": 64 * 1024 * 1024,
    "capture_align_trace.jsonl": 256 * 1024 * 1024,
    "mic.pcm": 18 * 60 * 60 * DIARIZATION_SAMPLE_RATE * 2,
    "system.pcm": 18 * 60 * 60 * DIARIZATION_SAMPLE_RATE * 2,
    "mic.wav": 18 * 60 * 60 * DIARIZATION_SAMPLE_RATE * 2 + 1024 * 1024,
    "system.wav": 18 * 60 * 60 * DIARIZATION_SAMPLE_RATE * 2 + 1024 * 1024,
    "audio.wav": 18 * 60 * 60 * DIARIZATION_SAMPLE_RATE * 2 + 1024 * 1024,
}
ARCHIVE_OUTPUT_LIMITS = {
    "transcript_archive.txt": 256 * 1024 * 1024,
    "archive_manifest.json": 256 * 1024 * 1024,
    "archive_term_candidates.json": 1024 * 1024,
}
MEETING_MEMORY_SOURCE_LIMITS = {
    "session.json": 4 * 1024 * 1024,
    "decisions.jsonl": 64 * 1024 * 1024,
}
MEETING_MEMORY_DB_LEASE_TIMEOUT_SECONDS = 0.05
MEETING_MEMORY_JSON_MAX_DEPTH = 32
MEETING_MEMORY_JSON_MAX_NODES = 100_000
MINUTES_SOURCE_LIMITS = {
    "session.json": 4 * 1024 * 1024,
    "archive_manifest.json": 32 * 1024 * 1024,
    "transcript.txt": 256 * 1024 * 1024,
    "transcript_archive.txt": 256 * 1024 * 1024,
    "utterances.jsonl": 256 * 1024 * 1024,
    "transcript_full.jsonl": 256 * 1024 * 1024,
}
MINUTES_JSON_MAX_DEPTH = 64
MINUTES_JSON_MAX_NODES = 1_000_000

# The scheduler stamps this only for managed children. Manual recovery runs
# intentionally omit it and retain their historical independent lifetime.
_PARENT_WATCH_INTERVAL_SEC = 0.1
_PARENT_DIED_EXIT_CODE = 75


def _managed_parent_pid(raw: str | None) -> int | None:
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise SystemExit("invalid managed post-job parent identity")
    if value <= 1:
        raise SystemExit("invalid managed post-job parent identity")
    return value


def _start_parent_death_watchdog(expected: int | None) -> threading.Thread | None:
    """Exit a managed durable worker promptly when its sidecar disappears.

    macOS has no Linux-style ``PR_SET_PDEATHSIG``. A daemon watchdog is the
    portable equivalent for these Python children. ``os._exit`` is deliberate:
    a blocked model client may never unwind cooperatively, while every post-job
    publication is already transaction/retry protected. The durable deferred
    promise remains authoritative and the replacement sidecar retries it.
    """
    if expected is None:
        return None
    def retire() -> None:
        # The one line that explains an otherwise silent sub-second exit.
        print(f"[post-job] sidecar process {expected} is not this worker's "
              "parent; exiting", flush=True)
        os._exit(_PARENT_DIED_EXIT_CODE)

    if os.getppid() != expected:
        retire()

    def watch() -> None:
        while True:
            time.sleep(_PARENT_WATCH_INTERVAL_SEC)
            if os.getppid() != expected:
                retire()

    thread = threading.Thread(
        target=watch,
        name="malbit-post-job-parent-watchdog",
        daemon=True,
    )
    thread.start()
    return thread


class EmptyRecording(RuntimeError):
    """The summary input has no text, as distinct from an unparseable transcript."""


class SummarySourceChanged(RuntimeError):
    """The admitted transcript changed before summary publication."""


class SummaryNotEligible(RuntimeError):
    """The session no longer has deferred summary work to publish."""


class MinutesSourceChanged(RuntimeError):
    """An admitted minutes input changed before publication."""


class MinutesNotEligible(RuntimeError):
    """The session no longer has deferred minutes work to publish."""


class MinutesPublicationCorrupt(RuntimeError):
    """The durable minutes generation is corrupt or contradictory."""


class MinutesRetryable(RuntimeError):
    """Minutes rendering/export infrastructure failed transiently."""


class OpenItemsSourceChanged(RuntimeError):
    """An admitted open-items input changed before publication."""


class OpenItemsNotEligible(RuntimeError):
    """The session no longer has deferred open-items work to publish."""


class OpenItemsRetryable(RuntimeError):
    """Open-items durable infrastructure failed transiently."""


class OpenItemsPublicationCorrupt(RuntimeError):
    """The open-items control chain or publication authority is corrupt."""


class OpenItemsWorkbookConflict(OpenItemsPublicationCorrupt):
    """A human-owned workbook already occupies the generated destination."""


class DiarizationSourceChanged(RuntimeError):
    """An admitted diarization input changed before publication."""


class DiarizationNotEligible(RuntimeError):
    """The session no longer has deferred diarization work to publish."""


class DiarizationPublicationCorrupt(RuntimeError):
    """A prepared generation cannot safely converge and must be quarantined."""


class FinalizeSourceChanged(RuntimeError):
    """The exact pending ASR/MT authority changed before publication."""


class FinalizeTranslationCooling(RuntimeError):
    def __init__(self, message: str, retry_at: float):
        super().__init__(message)
        self.retry_at = retry_at


class FinalizeNotEligible(RuntimeError):
    """The session no longer promises finalize work."""


class FinalizeGenerationCorrupt(RuntimeError):
    """Durable finalize generation evidence conflicts and cannot converge."""


class ArchiveSourceChanged(RuntimeError):
    """The exact archive input generation changed before publication."""


class ArchiveNotEligible(RuntimeError):
    """The session no longer promises archive work."""


class ArchivePublicationCorrupt(RuntimeError):
    """A prepared archive generation cannot safely converge."""


class VadRecoverySourceChanged(RuntimeError):
    """The exact admitted VAD-recovery authority changed before publication."""


class VadRecoveryNotEligible(RuntimeError):
    """The session no longer promises VAD-recovery work."""


class VadRecoveryPublicationCorrupt(RuntimeError):
    """A durable VAD-recovery generation cannot safely converge."""


class VadRecoveryRetryable(RuntimeError):
    """VAD-recovery audio/model infrastructure failed transiently."""


class MeetingMemorySourceChanged(RuntimeError):
    """The exact admitted meeting-memory authority changed before commit."""


class MeetingMemoryNotEligible(RuntimeError):
    """The session no longer promises meeting-memory work."""


class MeetingMemoryPublicationCorrupt(RuntimeError):
    """The durable catalog/receipt authority is corrupt or contradictory."""


class MeetingMemoryRetryable(RuntimeError):
    """Meeting-memory extraction or storage infrastructure failed transiently."""


def _atomic_write(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    if sys.platform == "win32":  # owner-only before content; rename keeps it
        from windows_session_output import create_private_file
        create_private_file(temporary, fresh=True)
    with temporary.open("w", encoding="utf-8") as output:
        output.write(text.rstrip() + "\n")
        output.flush()
        os.fsync(output.fileno())
    # Path.open("w") uses the process umask (typically 0o644) -- these
    # writers hold real meeting content (summary.txt/summary.json today).
    # 2026-08-21, same privacy class as minutes.py's docx writer / AU-06.
    try:
        os.chmod(temporary, 0o600)
    except OSError:
        pass
    if sys.platform == "win32":  # waits out a brief reader of the old file
        from windows_session_output import replace_file
        replace_file(temporary, path)
    else:
        os.replace(temporary, path)


def _atomic_write_json(path: Path, obj: dict) -> None:
    _atomic_write(path, json.dumps(obj, ensure_ascii=False, indent=2))


def _apply_replay_language_evidence(stt_engine, session) -> None:
    """Give a replay engine this session's language evidence, keyed by session
    so a reused engine never carries one session's language into the next."""
    key = str(session)
    if getattr(stt_engine, "_replay_evidence_session", None) == key:
        return
    import vad_recovery

    if not hasattr(stt_engine, "_replay_default_primary_lang"):
        stt_engine._replay_default_primary_lang = getattr(stt_engine, "primary_lang", "auto")
    stt_engine.primary_lang = (
        "ko" if vad_recovery._session_is_korean_dominant(session)
        else stt_engine._replay_default_primary_lang
    )
    stt_engine._replay_evidence_session = key


def finalize_deferred(session: Path) -> bool:
    try:
        state = json.loads((session / "session.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return (state.get("post_jobs") or {}).get("finalize") == "deferred"


def run_summary(session: Path) -> None:
    import summarize
    import authoritative_result
    import rolling_summary_wiring

    session = session.resolve()
    session_id = session.name

    def audio_bindings(source_name, source_text):
        if source_name != "transcript.txt":
            return {}
        try:
            return authoritative_result.summary_audio_bindings(
                session, session_id=session_id, transcript=source_text.encode("utf-8"),
            )
        except (authoritative_result.AuthoritativeResultError, OSError):
            # Optional audio lineage cannot turn an unproven join into a clip.
            return {}

    def source_snapshot() -> tuple[str, str, str, dict | None, str]:
        state_path = session / "session.json"
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("summary session authority is unavailable") from exc
        if state.get("session_id") != session_id:
            raise RuntimeError("summary session identity does not match its directory")
        if (state.get("post_jobs") or {}).get("summary") != "deferred":
            raise SummaryNotEligible(
                "summary is not deferred for this session identity"
            )
        from job_scheduler import summary_blocking_deps
        if any((state.get("post_jobs") or {}).get(kind) == "deferred"
               for kind in summary_blocking_deps(state, str(session))):
            raise SummarySourceChanged("summary dependency still has deferred work")
        meeting_type = state.get('meeting_type', 'other')
        if not isinstance(meeting_type, str) or meeting_type not in summarize._MEETING_TEMPLATES:
            meeting_type = 'other'
        recovery = state.get("summary_recovery")
        if recovery is not None:
            from summary_recovery import assert_owner
            # This validator returns the exact bounded, no-follow snapshot it
            # authenticated. Never materialize a separate unbounded input first.
            text = assert_owner(session, state, recovery)
            return recovery["source"], hashlib.sha256(text.encode("utf-8")).hexdigest(), text, recovery, meeting_type
        source = Path(summarize.preferred_transcript_path(str(session))).resolve()
        if source.parent != session or source.name not in {
            "transcript.txt",
            "transcript_archive.txt",
        }:
            raise RuntimeError("summary transcript source escaped its session")
        try:
            raw = source.read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise RuntimeError("summary transcript source is unavailable") from exc
        return source.name, hashlib.sha256(raw).hexdigest(), text, None, meeting_type

    # The first short lease admits one exact immutable input snapshot.  The
    # expensive model call below is pure: it owns no session file descriptor
    # and holds no purge-blocking producer lease.
    with session_lifecycle.artifact_producer(session_id):
        source_name, source_digest, source_text, recovery, meeting_type = source_snapshot()
        from job_scheduler import rolling_summary_published
        draft = None
        if (recovery is None and rolling_summary_wiring.ROLLING_SUMMARY
                and rolling_summary_published(str(session))):
            rolling_summary_wiring.reconcile_publication(session, source_text)
            draft = (session / "summary.json").read_bytes()
            saved = json.loads(draft)
            if (saved["rolling"].get("complete") is not False
                    or not saved.get("rolling_coverage") or finalize_deferred(session)):
                return
            from rolling_summary import RollingSummary
            rolling = RollingSummary.load(str(session), None)
            if rolling.last_line_id != saved["rolling"].get("last_line_id"):
                return
        source_audio = audio_bindings(source_name, source_text)
        from notes_fusion import shared_note_anchors
        user_notes = shared_note_anchors(str(session))
    entries = summarize.parse_transcript_text(source_text, audio_bindings=source_audio,
                                              citation_markers=draft is not None)
    if not entries:
        if not source_text.strip():
            raise EmptyRecording("session transcript is empty")
        raise RuntimeError("session transcript is empty")
    # K5: rows whose own ASR confidence was clearly low are omitted from the
    # model input rather than stated as fact. Best-effort: no utterance data
    # (or an unreadable file) marks nothing, exactly as before.
    try:
        summarize.mark_unclear_entries(
            entries, (session / "utterances.jsonl").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        pass
    try:
        if draft is not None:
            result = rolling_summary_wiring.refresh_tail(saved, entries, rolling)
            if result is None:
                return  # Keep the incomplete draft without delaying minutes for a full pass.
            text, structured = result
        else:
            text, structured = summarize.summarize_for_session(
                entries, **({'user_notes': user_notes} if user_notes else {}),
                **({'meeting_type': meeting_type} if meeting_type != 'other' else {}))
    except Exception as error:
        from job_scheduler import rolling_summary_published
        if recovery is None and rolling_summary_published(str(session)):
            # The notes Stop published stay on screen and on disk; the full
            # pass simply tries again later instead of ending the job as failed.
            raise SummarySourceChanged(
                f"full summary pass failed ({type(error).__name__}); "
                "the published notes stay") from error
        raise

    # Re-admit publication and prove the transcript selection and bytes are
    # still exactly those summarized.  A purge or archive replacement that
    # overtook inference therefore wins cleanly; stale output is never
    # published and a deleted session directory is never recreated.
    with session_lifecycle.artifact_producer(session_id), session_lifecycle.exclusive_operation(session_id, "post-job-session-state"):
        current_name, current_digest, _current_text, current_recovery, current_meeting_type = source_snapshot()
        if draft is not None and (session / "summary.json").read_bytes() != draft:
            raise SummarySourceChanged("rolling summary changed during inference")
        if current_meeting_type != meeting_type:
            raise SummarySourceChanged('summary meeting type changed during inference')
        # While finalize is still replaying it keeps appending to transcript.txt,
        # so the exact-bytes proof would never hold. The summary was built from
        # an immutable in-memory snapshot and is published as partial; the
        # scheduler refreshes it once after finalize completes.
        growing = (
            recovery is None and current_recovery is None
            and source_name == current_name == "transcript.txt"
            and finalize_deferred(session)
        )
        if not growing and audio_bindings(current_name, _current_text) != source_audio:
            raise SummarySourceChanged('summary audio lineage changed during inference')
        if shared_note_anchors(str(session)) != user_notes:
            raise SummarySourceChanged('summary user notes changed during inference')
        if current_name != source_name or current_recovery != recovery or (
            current_digest != source_digest and not growing
        ):
            raise SummarySourceChanged(
                "summary transcript changed during inference"
            )
        if recovery is not None:
            from summary_recovery import publication
            payload, paired = publication(recovery, text, structured)
            _atomic_write(session / "summary.txt", payload.decode("utf-8"))
            _atomic_write_json(session / "summary.json", paired)
        else:
            _atomic_write(session / "summary.txt", text)
            if structured is not None:
                _atomic_write_json(session / "summary.json", structured)


def _pcm_windows(
    pcm_path: Path,
    *,
    sample_rate: int = DIARIZATION_SAMPLE_RATE,
    window_seconds: int = DIARIZATION_WINDOW_SECONDS,
    overlap_seconds: int = DIARIZATION_OVERLAP_SECONDS,
    start_sample: int = 0,
):
    """Yield bounded float32 windows from canonical int16 PCM.

    The memmap remains int16 and lazy.  Only the current 45-second window is
    converted to float32, so an eight-hour recording never creates an
    eight-hour float array.  Five seconds of overlap gives the diarizer enough
    context to stitch speaker identities across window boundaries.
    """
    import numpy as np

    if not 30 <= window_seconds <= 60:
        raise ValueError("diarization windows must be between 30 and 60 seconds")
    if overlap_seconds < 0 or overlap_seconds >= window_seconds:
        raise ValueError("diarization overlap must be smaller than the window")
    window_samples = window_seconds * sample_rate
    stride_samples = (window_seconds - overlap_seconds) * sample_rate
    raw = np.memmap(pcm_path, dtype="<i2", mode="r")
    try:
        for start in range(start_sample, len(raw), stride_samples):
            end = min(start + window_samples, len(raw))
            # astype is intentionally scoped to this slice.  Do not move it to
            # `raw`: that would materialize the complete session.
            window = raw[start:end].astype(np.float32) / 32768.0
            yield start, window
            if end == len(raw):
                break
    finally:
        mmap = getattr(raw, "_mmap", None)
        if mmap is not None:
            mmap.close()


def _wav_windows(
    wav_path: Path,
    *,
    sample_rate: int = DIARIZATION_SAMPLE_RATE,
    window_seconds: int = DIARIZATION_WINDOW_SECONDS,
    overlap_seconds: int = DIARIZATION_OVERLAP_SECONDS,
):
    """Yield the same bounded float32 windows as :func:`_pcm_windows` from WAV."""
    import numpy as np
    import wave as _wave

    if not 30 <= window_seconds <= 60:
        raise ValueError("diarization windows must be between 30 and 60 seconds")
    if overlap_seconds < 0 or overlap_seconds >= window_seconds:
        raise ValueError("diarization overlap must be smaller than the window")
    window_samples = window_seconds * sample_rate
    stride_samples = (window_seconds - overlap_seconds) * sample_rate
    with _wave.open(wav_path if hasattr(wav_path, "read") else str(wav_path), "rb") as source:
        if (
            source.getnchannels() != 1
            or source.getsampwidth() != 2
            or source.getframerate() != sample_rate
            or source.getcomptype() != "NONE"
        ):
            raise RuntimeError("canonical WAV must be mono 16-bit PCM at 16 kHz")
        total_samples = source.getnframes()
        for start in range(0, total_samples, stride_samples):
            source.setpos(start)
            raw = source.readframes(min(window_samples, total_samples - start))
            if not raw:
                break
            window = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            yield start, window
            if start + len(window) >= total_samples:
                break


def _overlap_seconds(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _speaker_map(
    local_segments: list[tuple[float, float, int]],
    accepted: list[tuple[float, float, int]],
    next_speaker: int,
) -> tuple[dict[int, int], int]:
    """Map window-local clusters to stable session clusters using overlap."""
    scores: dict[tuple[int, int], float] = {}
    local_speakers = sorted({speaker for _, _, speaker in local_segments})
    for start, end, local in local_segments:
        for old_start, old_end, global_speaker in accepted:
            overlap = _overlap_seconds((start, end), (old_start, old_end))
            if overlap:
                key = (local, global_speaker)
                scores[key] = scores.get(key, 0.0) + overlap

    mapping: dict[int, int] = {}
    used_global: set[int] = set()
    # Greedy maximum-overlap assignment prevents two local clusters in the
    # same window from collapsing onto one established speaker.
    for (local, global_speaker), score in sorted(
        scores.items(), key=lambda item: (-item[1], item[0])
    ):
        if score <= 0 or local in mapping or global_speaker in used_global:
            continue
        mapping[local] = global_speaker
        used_global.add(global_speaker)
    for local in local_speakers:
        if local not in mapping:
            mapping[local] = next_speaker
            next_speaker += 1
    return mapping, next_speaker


def _merge_adjacent_segments(
    segments: list[tuple[float, float, int]],
) -> list[tuple[float, float, int]]:
    merged: list[tuple[float, float, int]] = []
    for start, end, speaker in sorted(segments):
        if end <= start:
            continue
        if merged and merged[-1][2] == speaker and start <= merged[-1][1] + 0.02:
            previous = merged[-1]
            merged[-1] = (previous[0], max(previous[1], end), speaker)
        else:
            merged.append((start, end, speaker))
    return merged


class DiarizationStitch:
    """Window-to-window speaker stitching state (what a resumed run restores)."""

    def __init__(self, accepted=None, next_speaker: int = 0, windows_done: int = 0):
        self.accepted: list[tuple[float, float, int]] = list(accepted or [])
        self.next_speaker = next_speaker
        self.windows_done = windows_done

    def add_window(self, start_sample: int, pcm, diarize_fn) -> None:
        offset = start_sample / DIARIZATION_SAMPLE_RATE
        local = [
            (offset + float(start), offset + float(end), int(speaker))
            for start, end, speaker in diarize_fn(pcm)
            if float(end) > float(start)
        ]
        mapping, self.next_speaker = _speaker_map(
            local, self.accepted, self.next_speaker
        )
        # The previous window owns the shared context.  Retain only the new
        # portion, clipping a turn that crosses the ownership boundary.
        emit_from = offset if self.windows_done == 0 else offset + float(
            DIARIZATION_OVERLAP_SECONDS
        )
        for start, end, speaker in local:
            clipped_start = max(start, emit_from)
            if end > clipped_start:
                self.accepted.append((clipped_start, end, mapping[speaker]))
        self.windows_done += 1

    def segments(self) -> list[tuple[float, float, int]]:
        return _merge_adjacent_segments(self.accepted)


def _diarize_windows(windows, diarize_fn, stitch=None) -> list[tuple[float, float, int]]:
    """Diarize bounded windows and stitch their local speaker labels."""
    stitch = stitch if stitch is not None else DiarizationStitch()
    for start_sample, pcm in windows:
        stitch.add_window(start_sample, pcm, diarize_fn)
    return stitch.segments()


def _diarize_pcm_windows(pcm_path: Path, diarize_fn) -> list[tuple[float, float, int]]:
    return _diarize_windows(_pcm_windows(pcm_path), diarize_fn)


def _diarize_pcm_resuming(pcm_file, session: Path, channel: str, audio_name: str, diarize_fn):
    """Today's windowed diarization, minus the windows already diarized while
    the meeting ran. Any doubt about the saved state means the full run."""
    import rolling_diarization

    try:
        resume = rolling_diarization.load_resume(session, channel, audio_name, pcm_file)
    except Exception as error:
        print(f"[diarize] partial state ignored: {error}", flush=True)
        resume = None
    if resume is None:
        return _diarize_pcm_windows(pcm_file, diarize_fn)
    stitch, start_sample, finished = resume
    windows = () if finished else _pcm_windows(pcm_file, start_sample=start_sample)
    return _diarize_windows(windows, diarize_fn, stitch)


def _diarize_wav_windows(wav_path: Path, diarize_fn) -> list[tuple[float, float, int]]:
    return _diarize_windows(_wav_windows(wav_path), diarize_fn)


def _read_diarization_source(
    directory_descriptor: int,
    name: str,
    *,
    required: bool = True,
) -> bytes | None:
    """Read one bounded regular single-link source through its directory FD."""
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=directory_descriptor)
    except FileNotFoundError:
        if required:
            raise RuntimeError(f"diarization source {name} is missing") from None
        return None
    except OSError as exc:
        raise RuntimeError(f"diarization source {name} is unavailable") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise RuntimeError(
                f"diarization source {name} is not an owned regular file"
            )
        limit = DIARIZATION_SOURCE_LIMITS[name]
        if before.st_size > limit:
            raise RuntimeError(f"diarization source {name} is oversized")
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(descriptor, 1024 * 1024):
            total += len(chunk)
            if total > limit:
                raise RuntimeError(f"diarization source {name} is oversized")
            chunks.append(chunk)
        after = os.fstat(descriptor)
        if (
            _diarization_file_identity(before)
            != _diarization_file_identity(after)
            or total != after.st_size
        ):
            raise DiarizationSourceChanged(
                f"diarization source {name} changed while snapshotting"
            )
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _diarization_file_identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
        value.st_nlink,
    )


def _diarization_directory_identity(value: os.stat_result) -> tuple[int, int, int]:
    """Stable owner identity; child creation legitimately changes timestamps."""
    return (value.st_dev, value.st_ino, value.st_mode)


def _diarization_source_names(directory_descriptor: int) -> set[str]:
    """Probe the finite audio allowlist through the admitted directory FD."""
    names: set[str] = set()
    for name in ("mic.pcm", "mic.wav", "system.pcm", "system.wav", "audio.wav"):
        try:
            os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise RuntimeError(f"diarization source {name} is unavailable") from exc
        names.add(name)
    return names


def _read_diarization_projection_at(directory_descriptor: int, name: str) -> bytes:
    """Read one bounded, stable helper output without following links."""
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=directory_descriptor)
    except OSError as exc:
        raise RuntimeError(f"diarization projection {name} is unavailable") from exc
    try:
        before = os.fstat(descriptor)
        limit = DIARIZATION_PROJECTION_LIMITS[name]
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_size > limit
        ):
            raise RuntimeError(f"diarization projection {name} is unsafe")
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(descriptor, 1024 * 1024):
            total += len(chunk)
            if total > limit:
                raise RuntimeError(f"diarization projection {name} is oversized")
            chunks.append(chunk)
        after = os.fstat(descriptor)
        if (
            _diarization_file_identity(before) != _diarization_file_identity(after)
            or total != after.st_size
        ):
            raise RuntimeError(f"diarization projection {name} changed while reading")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _validate_diarization_projection_at(
    directory_descriptor: int, name: str
) -> tuple[list[int], str]:
    """Stream-validate one staged UTF-8 output with O(1) working memory."""
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=directory_descriptor)
    except OSError as exc:
        raise RuntimeError(f"diarization projection {name} is unavailable") from exc
    try:
        before = os.fstat(descriptor)
        limit = DIARIZATION_PROJECTION_LIMITS[name]
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_size > limit
        ):
            raise RuntimeError(f"diarization projection {name} is unsafe")
        decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        digest = hashlib.sha256()
        total = 0
        while chunk := os.read(descriptor, 1024 * 1024):
            total += len(chunk)
            if total > limit:
                raise RuntimeError(f"diarization projection {name} is oversized")
            digest.update(chunk)
            try:
                decoder.decode(chunk, final=False)
            except UnicodeDecodeError as exc:
                raise RuntimeError(
                    f"diarization projection {name} is not UTF-8"
                ) from exc
        try:
            decoder.decode(b"", final=True)
        except UnicodeDecodeError as exc:
            raise RuntimeError(f"diarization projection {name} is not UTF-8") from exc
        after = os.fstat(descriptor)
        if (
            _diarization_file_identity(before) != _diarization_file_identity(after)
            or total != after.st_size
        ):
            raise RuntimeError(f"diarization projection {name} changed while reading")
        os.fsync(descriptor)
        identity = [
            after.st_dev, after.st_ino, after.st_mode, after.st_size,
            after.st_mtime_ns, after.st_nlink,
        ]
        return identity, digest.hexdigest()
    finally:
        os.close(descriptor)


def _directory_open_flags() -> int:
    return (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )


def _assert_private_directory(metadata: os.stat_result, *, label: str) -> None:
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or metadata.st_uid != os.geteuid()
        or metadata.st_nlink < 1
        or metadata.st_mode & 0o022
    ):
        raise DiarizationPublicationCorrupt(f"{label} is not a private owned directory")


def _open_private_directory(path: Path, *, label: str) -> tuple[int, tuple[int, int, int]]:
    try:
        descriptor = os.open(path, _directory_open_flags())
    except OSError as exc:
        raise DiarizationPublicationCorrupt(f"{label} is unavailable") from exc
    try:
        metadata = os.fstat(descriptor)
        _assert_private_directory(metadata, label=label)
        return descriptor, _diarization_directory_identity(metadata)
    except BaseException:
        os.close(descriptor)
        raise


def _open_private_directory_at(
    parent_descriptor: int, name: str, *, label: str
) -> tuple[int, tuple[int, int, int]]:
    try:
        descriptor = os.open(name, _directory_open_flags(), dir_fd=parent_descriptor)
    except OSError as exc:
        detail = "unsafe" if exc.errno in {errno.ELOOP, errno.ENOTDIR} else "unavailable"
        raise DiarizationPublicationCorrupt(f"{label} is {detail}") from exc
    try:
        metadata = os.fstat(descriptor)
        _assert_private_directory(metadata, label=label)
        return descriptor, _diarization_directory_identity(metadata)
    except BaseException:
        os.close(descriptor)
        raise


def _fsync_descriptor(descriptor: int) -> None:
    os.fsync(descriptor)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, _directory_open_flags())
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _file_identity_at(directory_descriptor: int, name: str) -> tuple[int, ...] | None:
    try:
        value = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return None
    return _diarization_file_identity(value)


def _file_publication_identity_at(
    directory_descriptor: int, name: str
) -> tuple[int, ...] | None:
    try:
        value = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return None
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_nlink,
    )


def _remove_fixed_diarization_work_at(
    parent_descriptor: int,
    name: str,
    *,
    expected_identity: tuple[int, int, int] | None = None,
) -> None:
    """Remove a known private work directory without re-resolving its parent."""
    try:
        descriptor, identity = _open_private_directory_at(
            parent_descriptor, name, label="diarization private work directory"
        )
    except DiarizationPublicationCorrupt:
        return
    try:
        if expected_identity is not None and identity != expected_identity:
            return
        allowed = (
            "mic.pcm",
            "mic.wav",
            "system.pcm",
            "system.wav",
            "audio.wav",
            "session.json",
            "name_observations.jsonl",
            "transcript.txt",
            "utterances.jsonl",
            "diarization.txt",
            DIARIZATION_TRANSACTION_INTENT,
            "verify",
        )
        examined = 0
        with os.scandir(descriptor) as entries:
            for entry in entries:
                examined += 1
                if examined > DIARIZATION_WORK_MEMBER_LIMIT or entry.name not in allowed:
                    return
                if entry.name == "verify":
                    try:
                        verify_descriptor, _verify_identity = _open_private_directory_at(
                            descriptor,
                            "verify",
                            label="diarization verification directory",
                        )
                    except DiarizationPublicationCorrupt:
                        return
                    try:
                        with os.scandir(verify_descriptor) as verify_entries:
                            if next(verify_entries, None) is not None:
                                return
                    finally:
                        os.close(verify_descriptor)
        for child in allowed:
            if child == "verify":
                continue
            try:
                os.unlink(child, dir_fd=descriptor)
            except FileNotFoundError:
                pass
        try:
            os.rmdir("verify", dir_fd=descriptor)
        except (FileNotFoundError, OSError):
            pass
        _fsync_descriptor(descriptor)
    finally:
        os.close(descriptor)
    try:
        current = os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
    except OSError:
        return
    if _diarization_directory_identity(current) != identity:
        return
    try:
        os.rmdir(name, dir_fd=parent_descriptor)
    except (FileNotFoundError, OSError):
        return
    _fsync_descriptor(parent_descriptor)


def _cleanup_orphan_diarization_work(session_descriptor: int) -> None:
    """Inspect/delete at most N legacy work dirs; foreign/nonempty dirs survive."""
    examined = 0
    truncated = False
    with os.scandir(session_descriptor) as entries:
        for entry in entries:
            if examined >= DIARIZATION_ORPHAN_SCAN_LIMIT:
                truncated = True
                break
            examined += 1
            if not _DIARIZATION_WORK_NAME.fullmatch(entry.name):
                continue
            try:
                descriptor, identity = _open_private_directory_at(
                    session_descriptor,
                    entry.name,
                    label="diarization orphan work directory",
                )
            except DiarizationPublicationCorrupt:
                continue
            try:
                # An intent makes this a prepared generation, never an orphan.
                if _file_identity_at(descriptor, DIARIZATION_TRANSACTION_INTENT) is not None:
                    continue
            finally:
                os.close(descriptor)
            _remove_fixed_diarization_work_at(
                session_descriptor, entry.name, expected_identity=identity
            )
    if truncated:
        print(
            "[diarization] orphan cleanup reached its bounded scan limit; "
            "possible work directories remain for operator inspection",
            flush=True,
        )


def _quarantine_diarization_publication(session: Path) -> None:
    """Retain one corrupt transaction under a non-runnable fixed name."""
    session_id = session.name
    try:
        with session_lifecycle.artifact_producer(session_id):
            session_descriptor, _session_identity = _open_private_directory(
                session, label="diarization session directory"
            )
            try:
                admitted = os.stat(
                    DIARIZATION_TRANSACTION_DIR,
                    dir_fd=session_descriptor,
                    follow_symlinks=False,
                )
                if stat.S_ISDIR(admitted.st_mode):
                    _assert_private_directory(
                        admitted, label="diarization publication directory"
                    )
                admitted_identity = _diarization_directory_identity(admitted)
                try:
                    os.stat(
                        DIARIZATION_QUARANTINE_DIR,
                        dir_fd=session_descriptor,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    current = os.stat(
                        DIARIZATION_TRANSACTION_DIR,
                        dir_fd=session_descriptor,
                        follow_symlinks=False,
                    )
                    if _diarization_directory_identity(current) != admitted_identity:
                        return
                    os.rename(
                        DIARIZATION_TRANSACTION_DIR,
                        DIARIZATION_QUARANTINE_DIR,
                        src_dir_fd=session_descriptor,
                        dst_dir_fd=session_descriptor,
                    )
                    _fsync_descriptor(session_descriptor)
            finally:
                os.close(session_descriptor)
    except (
        DiarizationPublicationCorrupt,
        session_lifecycle.SessionPurged,
        session_lifecycle.SessionWorkBusy,
        OSError,
    ):
        return


def _write_diarization_intent(path: Path | int, intent: dict) -> None:
    flags = (
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    owned_descriptor = None
    if isinstance(path, int):
        directory_descriptor = path
    else:
        owned_descriptor, _identity = _open_private_directory(
            path, label="diarization transaction directory"
        )
        directory_descriptor = owned_descriptor
    try:
        descriptor = os.open(
            DIARIZATION_TRANSACTION_INTENT,
            flags,
            0o600,
            dir_fd=directory_descriptor,
        )
        try:
            raw = (
                json.dumps(intent, sort_keys=True, separators=(",", ":")) + "\n"
            ).encode()
            view = memoryview(raw)
            while view:
                written = os.write(descriptor, view)
                if written <= 0:
                    raise OSError("short diarization intent write")
                view = view[written:]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        _fsync_descriptor(directory_descriptor)
    finally:
        if owned_descriptor is not None:
            os.close(owned_descriptor)


def _read_diarization_intent(path: Path | int) -> dict:
    owned_descriptor = None
    if isinstance(path, int):
        directory_descriptor = path
    else:
        owned_descriptor, _identity = _open_private_directory(
            path, label="diarization transaction directory"
        )
        directory_descriptor = owned_descriptor
    try:
        try:
            raw = _read_diarization_projection_at(
                directory_descriptor, DIARIZATION_TRANSACTION_INTENT
            )
        except RuntimeError as exc:
            raise DiarizationPublicationCorrupt(
                "diarization publication intent is missing or unsafe"
            ) from exc
    finally:
        if owned_descriptor is not None:
            os.close(owned_descriptor)
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DiarizationPublicationCorrupt(
            "diarization publication intent is corrupt"
        ) from exc
    projection_names = {"transcript.txt", "utterances.jsonl", "diarization.txt"}

    def identity(item, length):
        return (
            isinstance(item, list)
            and len(item) == length
            and all(isinstance(part, int) and not isinstance(part, bool) and part >= 0 for part in item)
        )

    def digest(item):
        return (
            isinstance(item, str)
            and len(item) == 64
            and all(char in "0123456789abcdef" for char in item)
        )

    if (
        not isinstance(value, dict)
        or set(value) != {
            "version", "session_id", "directory_identity", "transaction_identity", "originals",
            "outputs", "output_digests", "original_digests",
        }
        or value.get("version") != 1
        or not isinstance(value.get("session_id"), str)
        or not value["session_id"]
        or not identity(value.get("directory_identity"), 3)
        or not identity(value.get("transaction_identity"), 3)
        or not isinstance(value.get("originals"), dict)
        or set(value["originals"]) != projection_names
        or not identity(value["originals"].get("transcript.txt"), 6)
        or not identity(value["originals"].get("utterances.jsonl"), 6)
        or value["originals"].get("diarization.txt") is not None
        or not isinstance(value.get("outputs"), dict)
        or set(value["outputs"]) != projection_names
        or not all(identity(value["outputs"].get(name), 6) for name in projection_names)
        or not isinstance(value.get("output_digests"), dict)
        or set(value["output_digests"]) != projection_names
        or not all(digest(value["output_digests"].get(name)) for name in projection_names)
        or not isinstance(value.get("original_digests"), dict)
        or set(value["original_digests"]) != projection_names
        or not digest(value["original_digests"].get("transcript.txt"))
        or not digest(value["original_digests"].get("utterances.jsonl"))
        or value["original_digests"].get("diarization.txt") is not None
    ):
        raise DiarizationPublicationCorrupt(
            "diarization publication intent is invalid"
        )
    return value


def _open_projection_member_at(
    directory_descriptor: int, name: str, *, required: bool
) -> tuple[int, tuple[int, ...]] | None:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=directory_descriptor)
    except FileNotFoundError:
        if required:
            raise DiarizationPublicationCorrupt(f"diarization {name} is missing") from None
        return None
    except OSError as exc:
        raise DiarizationPublicationCorrupt(f"diarization {name} is unavailable") from exc
    try:
        metadata = os.fstat(descriptor)
        limit = DIARIZATION_PROJECTION_LIMITS[name]
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_size > limit
        ):
            raise DiarizationPublicationCorrupt(f"diarization {name} is unsafe")
        return descriptor, _diarization_file_identity(metadata)
    except BaseException:
        os.close(descriptor)
        raise


def _hash_open_projection(
    descriptor: int, name: str, expected_identity: tuple[int, ...]
) -> str:
    digest = hashlib.sha256()
    total = 0
    while chunk := os.read(descriptor, 1024 * 1024):
        total += len(chunk)
        if total > DIARIZATION_PROJECTION_LIMITS[name]:
            raise DiarizationPublicationCorrupt(f"diarization {name} is oversized")
        digest.update(chunk)
    metadata = os.fstat(descriptor)
    current = _diarization_file_identity(metadata)
    if current != expected_identity or total != metadata.st_size:
        raise DiarizationPublicationCorrupt(f"diarization {name} changed while hashing")
    return digest.hexdigest()


def _replace_diarization_member(
    transaction_descriptor: int, session_descriptor: int, name: str
) -> None:
    os.replace(
        name,
        name,
        src_dir_fd=transaction_descriptor,
        dst_dir_fd=session_descriptor,
    )




def _resume_diarization_publication(session: Path) -> bool:
    """Hash a prepared generation outside the lease, then commit by openat."""
    session_id = session.name
    opened: list[tuple[int, str, tuple[int, ...], str]] = []
    with session_lifecycle.artifact_producer(session_id):
        session_descriptor, owner_identity = _open_private_directory(
            session, label="diarization session directory"
        )
        try:
            try:
                os.stat(
                    DIARIZATION_TRANSACTION_DIR,
                    dir_fd=session_descriptor,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                return False
            transaction_descriptor, transaction_identity = _open_private_directory_at(
                session_descriptor,
                DIARIZATION_TRANSACTION_DIR,
                label="diarization publication directory",
            )
            try:
                intent = _read_diarization_intent(transaction_descriptor)
                if intent["session_id"] != session_id:
                    raise DiarizationPublicationCorrupt(
                        "diarization publication intent owner is invalid"
                    )
                if tuple(intent["directory_identity"]) != owner_identity:
                    raise DiarizationSourceChanged("diarization publication owner changed")
                if tuple(intent["transaction_identity"]) != transaction_identity:
                    raise DiarizationPublicationCorrupt(
                        "diarization publication directory changed"
                    )
                state_identity = _file_identity_at(session_descriptor, "session.json")
                state_raw = _read_diarization_projection_at(
                    session_descriptor, "session.json"
                )
                try:
                    state = json.loads(state_raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise DiarizationPublicationCorrupt(
                        "diarization session authority is corrupt"
                    ) from exc
                status = (state.get("post_jobs") or {}).get("diarization")
                if state.get("session_id") != session_id:
                    raise DiarizationPublicationCorrupt(
                        "diarization session authority owner is invalid"
                    )
                states: dict[str, tuple[str, tuple[int, ...]]] = {}
                runtime_identities: dict[str, dict[str, tuple[int, ...] | None]] = {}
                for name in ("transcript.txt", "utterances.jsonl", "diarization.txt"):
                    expected_output = tuple(intent["outputs"][name])
                    original_value = intent["originals"][name]
                    expected_original = (
                        tuple(original_value) if original_value is not None else None
                    )
                    current = _file_publication_identity_at(session_descriptor, name)
                    staged = _file_publication_identity_at(transaction_descriptor, name)
                    if current == expected_output:
                        states[name] = ("published", expected_output)
                        opened_member = _open_projection_member_at(
                            session_descriptor, name, required=True
                        )
                        runtime_identities[name] = {
                            "canonical": opened_member[1],
                            "staged": None,
                        }
                        expected_digest = intent["output_digests"][name]
                    elif current == expected_original and staged == expected_output:
                        states[name] = ("staged", expected_output)
                        opened_member = _open_projection_member_at(
                            transaction_descriptor, name, required=True
                        )
                        runtime_identities[name] = {
                            "canonical": None,
                            "staged": opened_member[1],
                        }
                        expected_digest = intent["output_digests"][name]
                        if current is not None:
                            original_member = _open_projection_member_at(
                                session_descriptor, name, required=True
                            )
                            runtime_identities[name]["canonical"] = original_member[1]
                            opened.append(
                                (
                                    original_member[0],
                                    name,
                                    original_member[1],
                                    intent["original_digests"][name],
                                )
                            )
                    else:
                        raise DiarizationPublicationCorrupt(
                            f"diarization publication generation conflict for {name}"
                        )
                    opened.append(
                        (opened_member[0], name, opened_member[1], expected_digest)
                    )
                already_complete = all(value[0] == "published" for value in states.values())
                if status != "deferred" and not (status == "complete" and already_complete):
                    raise DiarizationNotEligible(
                        "diarization publication is no longer eligible"
                    )
            finally:
                os.close(transaction_descriptor)
                if sys.exc_info()[0] is not None:
                    for descriptor, _name, _identity, _digest in opened:
                        os.close(descriptor)
                    opened.clear()
        finally:
            os.close(session_descriptor)

    # Potentially hundreds of MiB are hashed without blocking purge.
    try:
        try:
            for descriptor, name, identity, expected_digest in opened:
                if _hash_open_projection(descriptor, name, identity) != expected_digest:
                    raise DiarizationPublicationCorrupt(
                        f"diarization {name} digest does not match intent"
                    )
        except DiarizationPublicationCorrupt:
            if session_lifecycle.is_tombstoned(session_id):
                raise session_lifecycle.SessionPurged(
                    "session artifact production is fenced"
                ) from None
            raise
    finally:
        for descriptor, _name, _identity, _digest in opened:
            os.close(descriptor)

    with session_lifecycle.artifact_producer(session_id):
        session_descriptor, current_owner = _open_private_directory(
            session, label="diarization session directory"
        )
        try:
            transaction_descriptor, current_transaction = _open_private_directory_at(
                session_descriptor,
                DIARIZATION_TRANSACTION_DIR,
                label="diarization publication directory",
            )
            publication_scope = contextlib.ExitStack()
            try:
                if current_owner != owner_identity or current_transaction != transaction_identity:
                    raise DiarizationSourceChanged("diarization publication owner changed")
                if _file_identity_at(session_descriptor, "session.json") != state_identity:
                    raise DiarizationSourceChanged("diarization session authority changed")
                current_state = json.loads(
                    _read_diarization_projection_at(
                        session_descriptor, "session.json"
                    ).decode("utf-8")
                )
                current_status = (current_state.get("post_jobs") or {}).get("diarization")
                if current_status != status:
                    raise DiarizationNotEligible(
                        "diarization publication status changed"
                    )
                pass
                for name, (location, expected_output) in states.items():
                    current = _file_publication_identity_at(session_descriptor, name)
                    staged = _file_publication_identity_at(transaction_descriptor, name)
                    current_exact = _file_identity_at(session_descriptor, name)
                    staged_exact = _file_identity_at(transaction_descriptor, name)
                    if location == "published":
                        if (
                            current != expected_output
                            or staged is not None
                            or current_exact != runtime_identities[name]["canonical"]
                        ):
                            raise DiarizationPublicationCorrupt(
                                f"diarization published {name} changed before commit"
                            )
                    else:
                        original_value = intent["originals"][name]
                        expected_original = (
                            tuple(original_value) if original_value is not None else None
                        )
                        if (
                            current != expected_original
                            or staged != expected_output
                            or current_exact != runtime_identities[name]["canonical"]
                            or staged_exact != runtime_identities[name]["staged"]
                        ):
                            raise DiarizationPublicationCorrupt(
                                f"diarization staged {name} changed before commit"
                            )
                if status == "complete":
                    _remove_fixed_diarization_work_at(session_descriptor,
                        DIARIZATION_TRANSACTION_DIR, expected_identity=transaction_identity)
                    return True
                for name, (location, _expected_output) in states.items():
                    if location == "staged":
                        _replace_diarization_member(
                            transaction_descriptor, session_descriptor, name
                        )
                        _fsync_descriptor(session_descriptor)
                # Keep the intent until the parent durably marks the job
                # complete. A kill after the final rename but before that
                # parent write must still restart from this exact generation.
                return True
            finally:
                try:
                    publication_scope.close()
                finally:
                    os.close(transaction_descriptor)
        finally:
            os.close(session_descriptor)


def cleanup_completed_diarization_publication(session: Path) -> bool:
    """Constant-time parent cleanup after durable `complete` state."""
    session_descriptor, _owner_identity = _open_private_directory(
        session, label="diarization session directory"
    )
    try:
        try:
            transaction_descriptor, transaction_identity = _open_private_directory_at(
                session_descriptor,
                DIARIZATION_TRANSACTION_DIR,
                label="diarization publication directory",
            )
        except DiarizationPublicationCorrupt:
            return False
        try:
            intent = _read_diarization_intent(transaction_descriptor)
            state = json.loads(
                _read_diarization_projection_at(
                    session_descriptor, "session.json"
                ).decode("utf-8")
            )
            if (
                state.get("session_id") != session.name
                or (state.get("post_jobs") or {}).get("diarization") != "complete"
                or tuple(intent["directory_identity"])
                != _diarization_directory_identity(os.fstat(session_descriptor))
                or tuple(intent["transaction_identity"]) != transaction_identity
            ):
                return False
            for name in ("transcript.txt", "utterances.jsonl", "diarization.txt"):
                if (
                    _file_publication_identity_at(session_descriptor, name)
                    != tuple(intent["outputs"][name])
                    or _file_identity_at(transaction_descriptor, name) is not None
                ):
                    return False
        except (DiarizationPublicationCorrupt, RuntimeError, ValueError, json.JSONDecodeError):
            return False
        finally:
            os.close(transaction_descriptor)
        pass
        import rolling_diarization

        rolling_diarization.discard(session)
        _remove_fixed_diarization_work_at(
            session_descriptor,
            DIARIZATION_TRANSACTION_DIR,
            expected_identity=transaction_identity,
        )
        return _file_identity_at(session_descriptor, DIARIZATION_TRANSACTION_DIR) is None
    finally:
        os.close(session_descriptor)


def _open_diarization_regular(
    directory_descriptor: int,
    name: str,
    *,
    limit_name: str | None = None,
    required: bool = True,
) -> tuple[int, tuple[int, ...]] | None:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=directory_descriptor)
    except FileNotFoundError:
        if not required:
            return None
        raise RuntimeError(f"diarization source {name} is missing") from None
    except OSError as exc:
        raise RuntimeError(f"diarization source {name} is unavailable") from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise RuntimeError(
                f"diarization source {name} is not an owned regular file"
            )
        limit = DIARIZATION_SOURCE_LIMITS[limit_name or name]
        if metadata.st_size > limit:
            raise RuntimeError(f"diarization source {name} is oversized")
        if (limit_name or name) == "audio" and metadata.st_size <= 0:
            raise RuntimeError("canonical diarization audio is empty")
        return descriptor, _diarization_file_identity(metadata)
    except BaseException:
        os.close(descriptor)
        raise


def _read_open_diarization_source(
    descriptor: int,
    name: str,
    admitted_identity: tuple[int, ...],
    *,
    limit_name: str | None = None,
    destination: Path | None = None,
    destination_directory_descriptor: int | None = None,
    destination_name: str | None = None,
    hash_only: bool = False,
) -> tuple[bytes | None, str]:
    limit = DIARIZATION_SOURCE_LIMITS[limit_name or name]
    digest = hashlib.sha256()
    has_destination = (
        destination is not None or destination_directory_descriptor is not None
    )
    chunks: list[bytes] | None = None if has_destination or hash_only else []
    output = None
    try:
        if destination_directory_descriptor is not None:
            if destination_name is None or destination is not None:
                raise ValueError("descriptor destination requires exactly one name")
            output_descriptor = os.open(
                destination_name,
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0),
                0o600,
                dir_fd=destination_directory_descriptor,
            )
            try:
                output = os.fdopen(output_descriptor, "wb")
            except BaseException:
                os.close(output_descriptor)
                raise
        elif destination is not None:
            output = destination.open("xb")
        if output is not None:
            if os.name != "nt":
                os.fchmod(output.fileno(), 0o600)
        total = 0
        while chunk := os.read(descriptor, 1024 * 1024):
            total += len(chunk)
            if total > limit:
                raise RuntimeError(f"diarization source {name} is oversized")
            digest.update(chunk)
            if output is not None:
                output.write(chunk)
            elif chunks is not None:
                chunks.append(chunk)
        if output is not None:
            output.flush()
            os.fsync(output.fileno())
        current_identity = _diarization_file_identity(os.fstat(descriptor))
        if current_identity != admitted_identity or total != current_identity[3]:
            raise DiarizationSourceChanged(
                f"diarization source {name} changed while snapshotting"
            )
        return (b"".join(chunks) if chunks is not None else None), digest.hexdigest()
    finally:
        if output is not None:
            output.close()
        os.close(descriptor)


def _diarization_audio_choice(state: dict, names: set[str]) -> tuple[str, str]:
    counts = state.get("channel_sample_counts") or {}
    recorded = {
        channel
        for channel in ("mic", "system")
        if isinstance(counts, dict)
        and isinstance(counts.get(channel), int)
        and not isinstance(counts.get(channel), bool)
        and counts[channel] > 0
    }
    channel = (
        "system"
        if "system" in recorded or {"system.pcm", "system.wav"} & names
        else "mic"
    )
    for candidate in (f"{channel}.pcm", f"{channel}.wav"):
        if candidate in names:
            return channel, candidate
    if "audio.wav" in names:
        other = "system" if channel == "mic" else "mic"
        if (not recorded or recorded == {channel}) and not {
            f"{other}.pcm",
            f"{other}.wav",
        } & names:
            return channel, "audio.wav"
    raise RuntimeError(f"canonical {channel} audio is unavailable")


def _diarization_authority_bytes(state: dict) -> bytes:
    """The slice of session.json diarization depends on, as stable bytes.

    Summary/minutes/open_items run beside diarization and rewrite session.json
    (their own post_jobs entries, partial markers). Binding the whole file made
    every such write fail the long pass as "inputs changed" at publish time.
    """
    jobs = state.get("post_jobs")
    return json.dumps(
        {
            "session_id": state.get("session_id"),
            "diarization": jobs.get("diarization") if isinstance(jobs, dict) else None,
            "channel_sample_counts": state.get("channel_sample_counts"),
        },
        sort_keys=True,
    ).encode("utf-8")


def _diarization_snapshot(
    session: Path, snapshot_directory: Path | int, *, copy_audio: bool = True
) -> dict:
    """Bind descriptors under a short lease, then read/hash without the lease."""
    directory_flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptors: dict[str, tuple[int, tuple[int, ...]]] = {}
    with session_lifecycle.artifact_producer(session.name):
        try:
            directory_descriptor = os.open(session, directory_flags)
        except OSError as exc:
            raise RuntimeError("diarization session directory is unavailable") from exc
        try:
            directory_identity = _diarization_directory_identity(
                os.fstat(directory_descriptor)
            )
            state_raw = _read_diarization_source(directory_descriptor, "session.json")
            try:
                state = json.loads(state_raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, AttributeError) as exc:
                raise RuntimeError("diarization session authority is unavailable") from exc
            if state.get("session_id") != session.name:
                raise RuntimeError(
                    "diarization session identity does not match its directory"
                )
            if (state.get("post_jobs") or {}).get("diarization") != "deferred":
                raise DiarizationNotEligible(
                    "diarization is not deferred for this session identity"
                )
            names = _diarization_source_names(directory_descriptor)
            channel, audio_name = _diarization_audio_choice(state, names)
            preserve_transcript = _file_identity_at(directory_descriptor, AUTHORITATIVE_RESULT_DB) is not None
            for name, limit_name, required in (
                ("utterances.jsonl", None, True),
                ("transcript.txt", None, True),
                ("name_observations.jsonl", None, False),
                (audio_name, "audio", True),
            ):
                opened = _open_diarization_regular(
                    directory_descriptor,
                    name,
                    limit_name=limit_name,
                    required=required,
                )
                if opened is not None:
                    descriptors[name] = opened
        except BaseException:
            for descriptor, _identity in descriptors.values():
                os.close(descriptor)
            raise
        finally:
            os.close(directory_descriptor)

    # No producer lease is held from here through the potentially multi-GiB
    # copy/hash. A purge can therefore overtake this work; the open descriptors
    # preserve the admitted bytes and publication later requires fresh authority.
    raw_sources: dict[str, bytes] = {"session.json": _diarization_authority_bytes(state)}
    identities: dict[str, tuple[int, ...]] = {}
    try:
        for name in ("utterances.jsonl", "transcript.txt", "name_observations.jsonl"):
            opened = descriptors.pop(name, None)
            if opened is None:
                raw_sources[name] = b""
                continue
            descriptor, identity = opened
            identities[name] = identity
            raw, _digest = _read_open_diarization_source(
                descriptor, name, identity
            )
            raw_sources[name] = raw
        descriptor, audio_identity = descriptors.pop(audio_name)
        identities[audio_name] = audio_identity
        audio_copy = (
            snapshot_directory / audio_name
            if copy_audio and isinstance(snapshot_directory, Path)
            else None
        )
        _raw, audio_digest = _read_open_diarization_source(
            descriptor,
            audio_name,
            audio_identity,
            limit_name="audio",
            destination=audio_copy,
            destination_directory_descriptor=(
                snapshot_directory
                if copy_audio and isinstance(snapshot_directory, int)
                else None
            ),
            destination_name=(
                audio_name
                if copy_audio and isinstance(snapshot_directory, int)
                else None
            ),
            hash_only=not copy_audio,
        )
        audio_size = audio_identity[3]
    finally:
        for descriptor, _identity in descriptors.values():
            os.close(descriptor)

    sources = raw_sources
    digest = hashlib.sha256()
    for name, raw in sources.items():
        digest.update(name.encode("utf-8") + b"\0" + raw + b"\0")
    digest.update(audio_name.encode("utf-8") + b"\0")
    digest.update(audio_digest.encode("ascii") + b"\0")
    digest.update(str(audio_size).encode("ascii"))
    return {
        "digest": digest.hexdigest(),
        "channel": channel,
        "audio_name": audio_name,
        "audio_path": Path(audio_name) if copy_audio else None,
        "audio_digest": audio_digest,
        "audio_size": audio_size,
        "sources": sources,
        "state": state,
        "directory_identity": directory_identity,
        "source_identities": identities,
        "preserve_transcript": preserve_transcript,
    }


def _revalidate_diarization_authority(session: Path, snapshot: dict) -> None:
    """Constant-time final path/identity/status check under publication lease."""
    directory_flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        directory_descriptor = os.open(session, directory_flags)
    except OSError as exc:
        raise DiarizationSourceChanged("diarization session path changed") from exc
    try:
        if _diarization_directory_identity(os.fstat(directory_descriptor)) != snapshot[
            "directory_identity"
        ]:
            raise DiarizationSourceChanged("diarization session directory changed")
        state_raw = _read_diarization_source(directory_descriptor, "session.json")
        try:
            state = json.loads(state_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, AttributeError) as exc:
            raise RuntimeError("diarization session authority is unavailable") from exc
        if state.get("session_id") != session.name:
            raise RuntimeError("diarization session identity does not match its directory")
        if (state.get("post_jobs") or {}).get("diarization") != "deferred":
            raise DiarizationNotEligible(
                "diarization is no longer deferred for this session identity"
            )
        if _diarization_authority_bytes(state) != snapshot["sources"]["session.json"]:
            raise DiarizationSourceChanged("diarization session authority changed")
        preserves = _file_identity_at(directory_descriptor, AUTHORITATIVE_RESULT_DB) is not None
        if preserves != snapshot["preserve_transcript"]:
            raise DiarizationSourceChanged("diarization transcript authority changed")
        for name, identity in snapshot["source_identities"].items():
            try:
                current = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
            except OSError as exc:
                raise DiarizationSourceChanged(
                    f"diarization source {name} changed"
                ) from exc
            if _diarization_file_identity(current) != identity:
                raise DiarizationSourceChanged(
                    f"diarization source {name} changed"
                )
    finally:
        os.close(directory_descriptor)


def run_diarization(session: Path) -> None:
    session = session.resolve()
    with session_lifecycle.exclusive_operation(
        session.name, "diarization", timeout=2.0
    ):
        _run_diarization_serialized(session)




def _run_diarization_serialized(session: Path) -> None:
    import numpy as np
    import diarize
    from main import SessionRecorder, _spans_from_manifest

    session_id = session.name
    # A prepared publication from an interrupted child is authoritative.  It
    # must finish (or fail closed) before any retry can snapshot canonical
    # files that may already contain one member of that generation.
    if _resume_diarization_publication(session):
        return
    staging_name = f".diarization-work-{uuid.uuid4().hex}"
    staging_descriptor = None
    owner_descriptor = None
    staging_identity = None
    pass
    with session_lifecycle.artifact_producer(session_id):
        session_descriptor, session_identity = _open_private_directory(
            session, label="diarization session directory"
        )
        try:
            _cleanup_orphan_diarization_work(session_descriptor)
            os.mkdir(staging_name, 0o700, dir_fd=session_descriptor)
            try:
                staging_descriptor, staging_identity = _open_private_directory_at(
                    session_descriptor,
                    staging_name,
                    label="diarization private work directory",
                )
                owner_descriptor = os.dup(session_descriptor)
                _fsync_descriptor(session_descriptor)
            except BaseException:
                if owner_descriptor is not None:
                    os.close(owner_descriptor)
                    owner_descriptor = None
                if staging_descriptor is not None:
                    os.close(staging_descriptor)
                    staging_descriptor = None
                _remove_fixed_diarization_work_at(session_descriptor,
                    staging_name, expected_identity=staging_identity)
                raise
        finally:
            os.close(session_descriptor)
    assert staging_descriptor is not None
    assert owner_descriptor is not None
    assert staging_identity is not None
    installed_transaction = False
    try:
        # Descriptor admission is leased, but the potentially multi-GiB copy
        # is not. The model reads an external private copy and has no
        # descriptor into canonical input. The private work directory is
        # created while admitted; purge may unlink it during the copy/model,
        # and this worker never recreates it by path.
        snapshot = _diarization_snapshot(session, staging_descriptor)

        if snapshot["directory_identity"] != session_identity:
            if session_lifecycle.is_tombstoned(session_id):
                raise session_lifecycle.SessionPurged(
                    "session artifact production is fenced"
                )
            raise DiarizationSourceChanged(
                "diarization inputs changed during inference"
            )
        if _diarization_directory_identity(os.fstat(staging_descriptor)) != staging_identity:
            raise DiarizationSourceChanged("diarization private staging changed")

        # Anchor all legacy path opens to the retained directory descriptor.
        # Replacing the visible work path cannot redirect helper I/O.
        stage_path = session / staging_name
        with contextlib.ExitStack():
            opened = _open_diarization_regular(staging_descriptor,
                snapshot["audio_name"], limit_name="audio")
            with os.fdopen(opened[0], "rb") as audio_file:
                segments = (
                    _diarize_pcm_resuming(
                        audio_file, session, snapshot["channel"],
                        snapshot["audio_name"], diarize.diarize,
                    )
                    if snapshot["audio_name"].endswith(".pcm")
                    else _diarize_wav_windows(audio_file, diarize.diarize)
                )
            try:
                visible_staging = os.stat(
                    staging_name,
                    dir_fd=owner_descriptor,
                    follow_symlinks=False,
                )
            except OSError as exc:
                if session_lifecycle.is_tombstoned(session_id):
                    raise session_lifecycle.SessionPurged(
                        "session artifact production is fenced"
                    ) from exc
                raise DiarizationSourceChanged(
                    "diarization private staging changed"
                ) from exc
            if (
                _diarization_directory_identity(visible_staging)
                != staging_identity
            ):
                raise DiarizationSourceChanged(
                    "diarization private staging changed"
                )
            for name, raw in snapshot["sources"].items():
                if raw or name != "name_observations.jsonl":
                    _write_stage_output_at(staging_descriptor, name, raw)
            manifest_source = _open_diarization_regular(staging_descriptor, "utterances.jsonl")
            try:
                spans = _spans_from_manifest(f"/dev/fd/{manifest_source[0]}")
            finally:
                os.close(manifest_source[0])
            def open_render_input(name):
                pass
                admitted = _open_diarization_regular(staging_descriptor, name, required=False)
                if admitted is None:
                    raise FileNotFoundError(name)
                return os.fdopen(admitted[0], "r", encoding="utf-8")
            def write_render_output(name, payload):
                if snapshot["preserve_transcript"] and name in {"transcript.txt", "utterances.jsonl"}:
                    # The authoritative store owns byte offsets into these
                    # projections. Publish the separate speaker timeline and
                    # keep the staged copies of the transcript and rows exact.
                    return
                _write_stage_output_at(staging_descriptor, name, payload)

            SessionRecorder._maybe_diarize(
                    str(stage_path),
                    np.empty(0, dtype=np.float32),
                    spans,
                    diar_channel=snapshot["channel"],
                    segments=segments,
                    synchronous=True,
                    input_opener=open_render_input,
                    output_writer=write_render_output,
                )
        if _diarization_directory_identity(os.fstat(staging_descriptor)) != staging_identity:
            raise DiarizationSourceChanged("diarization private staging changed")
        # Stream-validate, flush, and freeze exact output identities before
        # durable intent. This is O(1) memory even at the configured maxima.
        output_identities = {}
        output_digests = {}
        for name in ("transcript.txt", "utterances.jsonl", "diarization.txt"):
            identity, digest = _validate_diarization_projection_at(
                staging_descriptor, name
            )
            output_identities[name] = identity
            output_digests[name] = digest

        # Re-hash through descriptors admitted by another short lease, but do
        # the large reads after releasing it so purge latency is independent
        # of meeting size.
        os.mkdir("verify", 0o700, dir_fd=staging_descriptor)
        verification_descriptor, verification_identity = _open_private_directory_at(
            staging_descriptor, "verify", label="diarization verification directory"
        )
        try:
            current = _diarization_snapshot(
                session, verification_descriptor, copy_audio=False
            )
        finally:
            os.close(verification_descriptor)
        if (
            current["digest"] != snapshot["digest"]
            or current["directory_identity"] != snapshot["directory_identity"]
            or current["source_identities"] != snapshot["source_identities"]
        ):
            raise DiarizationSourceChanged(
                "diarization inputs changed during inference"
            )
        # Final publication authority is constant-time: directory identity,
        # status, and every already-hashed file identity are checked before
        # any projection lands.
        with session_lifecycle.artifact_producer(session_id):
            _revalidate_diarization_authority(session, current)
            session_descriptor, current_session_identity = _open_private_directory(
                session, label="diarization session directory"
            )
            try:
                if current_session_identity != session_identity:
                    raise DiarizationSourceChanged("diarization session directory changed")
                try:
                    current_staging = os.stat(
                        staging_name,
                        dir_fd=session_descriptor,
                        follow_symlinks=False,
                    )
                except OSError as exc:
                    raise DiarizationSourceChanged(
                        "diarization private staging changed"
                    ) from exc
                if (
                    _diarization_directory_identity(current_staging)
                    != staging_identity
                ):
                    raise DiarizationSourceChanged(
                        "diarization private staging changed"
                    )
                # Discard copied inference-only inputs.  The fixed transaction
                # contains only three already-fsynced projections and a small
                # intent; every operation after intent is a constant-time rename.
                for name in tuple(snapshot["sources"]):
                    if name not in {"transcript.txt", "utterances.jsonl"}:
                        try:
                            os.unlink(name, dir_fd=staging_descriptor)
                        except FileNotFoundError:
                            pass
                try:
                    os.unlink(snapshot["audio_name"], dir_fd=staging_descriptor)
                except FileNotFoundError:
                    pass
                try:
                    os.rmdir("verify", dir_fd=staging_descriptor)
                except OSError:
                    pass
                intent = {
                "version": 1,
                "session_id": session_id,
                "directory_identity": list(snapshot["directory_identity"]),
                "transaction_identity": list(staging_identity),
                "originals": {
                    "transcript.txt": list(_file_publication_identity_at(session_descriptor, "transcript.txt")),
                    "utterances.jsonl": list(_file_publication_identity_at(session_descriptor, "utterances.jsonl")),
                    "diarization.txt": None,
                },
                "outputs": output_identities,
                "output_digests": output_digests,
                "original_digests": {
                    "transcript.txt": hashlib.sha256(
                        snapshot["sources"]["transcript.txt"]
                    ).hexdigest(),
                    "utterances.jsonl": hashlib.sha256(
                        snapshot["sources"]["utterances.jsonl"]
                    ).hexdigest(),
                    "diarization.txt": None,
                },
                }
                _write_diarization_intent(staging_descriptor, intent)
                if sys.platform == "win32":  # a held folder cannot be renamed there
                    staging_descriptor = os.close(staging_descriptor)
                try:
                    os.rename(staging_name, DIARIZATION_TRANSACTION_DIR,
                        src_dir_fd=session_descriptor, dst_dir_fd=session_descriptor)
                    installed_transaction = True
                except OSError:
                    # A concurrent/restart worker may have installed an exact
                    # transaction first. It owns convergence; never replace it.
                    transaction_descriptor, _transaction_identity = (
                        _open_private_directory_at(
                            session_descriptor,
                            DIARIZATION_TRANSACTION_DIR,
                            label="diarization publication directory",
                        )
                    )
                    os.close(transaction_descriptor)
                    _remove_fixed_diarization_work_at(
                        session_descriptor,
                        staging_name,
                        expected_identity=staging_identity,
                    )
                _fsync_descriptor(session_descriptor)
            finally:
                os.close(session_descriptor)
        if not _resume_diarization_publication(session):
            raise RuntimeError("diarization publication intent was lost")
    except OSError:
        if session_lifecycle.is_tombstoned(session_id):
            raise session_lifecycle.SessionPurged(
                "session artifact production is fenced"
            ) from None
        raise
    finally:
        if staging_descriptor is not None:
            os.close(staging_descriptor)
        os.close(owner_descriptor)
        pass
        if not installed_transaction:
            try:
                session_descriptor, current_session_identity = _open_private_directory(
                    session, label="diarization session directory"
                )
            except (DiarizationPublicationCorrupt, OSError):
                session_descriptor = None
            if session_descriptor is not None:
                try:
                    if current_session_identity == session_identity:
                        _remove_fixed_diarization_work_at(
                            session_descriptor,
                            staging_name,
                            expected_identity=staging_identity,
                        )
                finally:
                    os.close(session_descriptor)


def _finalize_session_authority(
    session: Path,
    *,
    expected_identity: tuple[int, int, int] | None = None,
) -> tuple[int, tuple[int, int, int], dict]:
    """Open one no-follow session authority and validate finalize eligibility.

    The descriptor remains the caller's responsibility.  Keeping identity
    separate from mutable timestamps lets append-only evidence advance while
    still rejecting a swapped session directory at every publication lease.
    """
    try:
        descriptor, identity = _open_private_directory(
            session, label="finalize session directory"
        )
    except DiarizationPublicationCorrupt as exc:
        raise FinalizeSourceChanged(
            "finalize session directory is unavailable or unsafe"
        ) from exc
    try:
        if expected_identity is not None and identity != expected_identity:
            raise FinalizeSourceChanged("finalize session directory changed")
        raw = _read_diarization_source(descriptor, "session.json")
        try:
            state = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("finalize session authority is corrupt") from exc
        if state.get("session_id") != session.name:
            raise RuntimeError("finalize session identity is inconsistent")
        status = (state.get("post_jobs") or {}).get("finalize")
        if status != "deferred":
            raise FinalizeNotEligible(
                "finalize is not deferred for this session identity"
            )
        return descriptor, identity, state
    except BaseException:
        os.close(descriptor)
        raise


def _finalize_exact_pending_job(
    session: Path, expected: dict, *, audio_proofs=None, journal_prefixes=None,
) -> None:
    """Prove one pending row still has the exact admitted identity/bounds."""
    job_id = str(expected.get("job_id") or "")
    ownership = _journal()._fold_pending_final_ownership(
        str(session), include_mt_completions=False, audio_proofs=audio_proofs,
        journal_prefixes=journal_prefixes,
    )
    current = ownership["pending_by_id"].get(job_id)
    if current is None or job_id not in {
        str(row.get("job_id") or "") for row in ownership["unresolved"]
    }:
        raise FinalizeSourceChanged("pending-final ownership changed")
    fields = (
        "session_id", "job_id", "utterance_id", "channel", "audio_start",
        "audio_end", "audio_start_sample", "audio_end_sample",
    )
    if any(current.get(field) != expected.get(field) for field in fields):
        raise FinalizeSourceChanged("pending-final source changed")


def _finalize_exact_mt_job(session: Path, expected: dict) -> None:
    """Prove one frozen MT admission is still unresolved and byte-identical."""
    job_id = str(expected.get("job_id") or "")
    current = _journal().read_unresolved_mt_admission(str(session), job_id)
    if current != expected:
        raise FinalizeSourceChanged("admitted MT source changed")


def _ensure_finalize_generation_intent(
    session: Path,
    job: dict,
    *,
    source_kind: str,
    source_sha256: str,
    journal_prefixes=None,
) -> str:
    """Durably bind one deterministic compute generation before model work.

    Exact duplicate rows are harmless under concurrent manual/scheduled
    runners; a conflicting row for the same job is corruption and fails
    closed. The later ASR proof/recovery bundle or authoritative-result
    transaction is the durable computed output for this generation.
    """
    if source_kind not in {"pending_audio", "admitted_mt"} or not re.fullmatch(
        r"[0-9a-f]{64}", source_sha256
    ):
        raise RuntimeError("finalize generation source identity is invalid")
    binding = {
        "version": 1,
        "session_id": str(job.get("session_id") or ""),
        "job_id": str(job.get("job_id") or ""),
        "source_kind": source_kind,
        "source_sha256": source_sha256,
        "channel": str(job.get("channel") or ""),
        "audio_start_sample": job.get("audio_start_sample"),
        "audio_end_sample": job.get("audio_end_sample"),
    }
    generation_sha256 = hashlib.sha256(
        json.dumps(binding, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    row = {
        "event": "finalize_generation_intent",
        **binding,
        "generation_sha256": generation_sha256,
    }
    journal = _journal()
    directory = str(session)
    with journal._pending_final_ownership_lock(directory):
        found = False
        for existing in journal._strict_journal_rows(
            str(session / "events.jsonl"), journal_prefixes=journal_prefixes,
        ):
            if (
                existing.get("event") == "finalize_generation_intent"
                and existing.get("job_id") == binding["job_id"]
            ):
                comparable = {key: existing.get(key) for key in row}
                if comparable != row:
                    raise FinalizeGenerationCorrupt("finalize generation intent conflicts")
                found = True
        if not found:
            journal._append_pending_final_ownership_row(
                directory, "events.jsonl", row, lock_held=True,
            )
    return generation_sha256


def finalize_generation_prepared(session: Path) -> bool:
    """Return whether exact durable finalize intent still needs convergence."""
    try:
        state = json.loads((session / "session.json").read_text(encoding="utf-8"))
        if (
            state.get("session_id") != session.name
            or (state.get("post_jobs") or {}).get("finalize") != "deferred"
        ):
            return False
        ownership = _journal()._fold_pending_final_ownership(str(session))
        pending = {
            str(row.get("job_id") or ""): row for row in ownership["unresolved"]
        }
        admitted = {
            str(row.get("job_id") or ""): row for row in ownership["unresolved_mt"]
        }
        prepared = False
        seen: dict[str, dict] = {}
        for row in _journal()._strict_journal_rows(str(session / "events.jsonl")):
            if row.get("event") != "finalize_generation_intent":
                continue
            binding = {
                key: row.get(key)
                for key in (
                    "version", "session_id", "job_id", "source_kind",
                    "source_sha256", "channel", "audio_start_sample",
                    "audio_end_sample",
                )
            }
            expected = hashlib.sha256(
                json.dumps(
                    binding, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            ).hexdigest()
            job_id = str(binding["job_id"] or "")
            if (
                binding["version"] != 1
                or binding["session_id"] != session.name
                or binding["source_kind"] not in {"pending_audio", "admitted_mt"}
                or not re.fullmatch(
                    r"[0-9a-f]{64}", str(binding["source_sha256"])
                )
                or row.get("generation_sha256") != expected
                or (job_id in seen and seen[job_id] != binding)
            ):
                return False
            seen[job_id] = binding
            source = (
                pending.get(job_id)
                if binding["source_kind"] == "pending_audio"
                else admitted.get(job_id)
            )
            if source is not None:
                prepared = True
        return prepared
    except Exception:
        return False


def _finalize_audio_snapshot_at(
    directory_descriptor: int,
    state: dict,
    channel: str,
    start_sec: float,
    end_sec: float,
    *,
    pad_sec: float,
    start_sample_exact: int | None,
    end_sample_exact: int | None,
    directory_path: Path | None = None,
    segmented_reader=None,
) -> tuple[object | None, str | None, int, str | None]:
    """Read one bounded audio slice through the admitted directory FD.

    Returns ``(float32_audio, digest, total_samples, source_name)``.  The
    digest covers the exact unpadded range when exact bounds are present.
    """
    import numpy as np

    names = (f"{channel}.pcm", f"{channel}.wav")
    selected = None
    for name in names:
        identity = _file_identity_at(directory_descriptor, name)
        if identity is not None:
            selected = name
            break
    if selected is None:
        mixed = _file_identity_at(directory_descriptor, "audio.wav")
        counts = state.get("channel_sample_counts") or {}
        recorded = {
            name for name in ("mic", "system")
            if isinstance(counts.get(name), int)
            and not isinstance(counts.get(name), bool)
            and counts[name] > 0
        }
        other = "system" if channel == "mic" else "mic"
        other_present = any(
            _file_identity_at(directory_descriptor, f"{other}{suffix}") is not None
            for suffix in (".pcm", ".wav")
        )
        if mixed is not None and ((recorded == {channel}) or (not recorded and not other_present)):
            selected = "audio.wav"
    if selected is None:
        return None, None, 0, None

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(selected, flags, dir_fd=directory_descriptor)
    except OSError as exc:
        raise FinalizeSourceChanged("finalize audio source changed") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise RuntimeError("finalize audio source is unsafe")
        if selected.endswith(".pcm"):
            if before.st_size % 2:
                raise RuntimeError("canonical replay PCM is truncated")
            total_samples = before.st_size // 2
            pad_samples = max(0, int(pad_sec * FINALIZE_SAMPLE_RATE))
            left = max(0, int(start_sample_exact) - pad_samples) if start_sample_exact is not None else max(0, int((start_sec - pad_sec) * FINALIZE_SAMPLE_RATE))
            right = min(total_samples, int(end_sample_exact) + pad_samples) if end_sample_exact is not None else min(total_samples, int((end_sec + pad_sec) * FINALIZE_SAMPLE_RATE))
            if right <= left:
                return None, None, total_samples, selected
            if right - left > FINALIZE_SNAPSHOT_MAX_SECONDS * FINALIZE_SAMPLE_RATE:
                raise RuntimeError("finalize audio snapshot exceeds its byte bound")
            with os.fdopen(os.dup(descriptor), "rb") as source:
                source.seek(left * 2)
                raw = source.read((right - left) * 2)
            if len(raw) != (right - left) * 2:
                raise FinalizeSourceChanged("finalize PCM changed while snapshotting")
            exact_digest = hashlib.sha256(raw).hexdigest()
            if start_sample_exact is not None and end_sample_exact is not None:
                offset = (int(start_sample_exact) - left) * 2
                length = (int(end_sample_exact) - int(start_sample_exact)) * 2
                exact_digest = hashlib.sha256(raw[offset:offset + length]).hexdigest()
            audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        else:
            import wave as _wave
            with os.fdopen(os.dup(descriptor), "rb") as source_file:
                with _wave.open(source_file, "rb") as source:
                    if (
                        source.getnchannels() != 1
                        or source.getsampwidth() != 2
                        or source.getframerate() != FINALIZE_SAMPLE_RATE
                        or source.getcomptype() != "NONE"
                    ):
                        raise RuntimeError(
                            "canonical replay WAV must be mono 16-bit PCM at 16 kHz"
                        )
                    total_samples = source.getnframes()
                    pad_samples = max(0, int(pad_sec * FINALIZE_SAMPLE_RATE))
                    left = max(0, int(start_sample_exact) - pad_samples) if start_sample_exact is not None else max(0, int((start_sec - pad_sec) * FINALIZE_SAMPLE_RATE))
                    right = min(total_samples, int(end_sample_exact) + pad_samples) if end_sample_exact is not None else min(total_samples, int((end_sec + pad_sec) * FINALIZE_SAMPLE_RATE))
                    if right <= left:
                        return None, None, total_samples, selected
                    if (
                        right - left
                        > FINALIZE_SNAPSHOT_MAX_SECONDS * FINALIZE_SAMPLE_RATE
                    ):
                        raise RuntimeError(
                            "finalize audio snapshot exceeds its byte bound"
                        )
                    source.setpos(left)
                    raw = source.readframes(right - left)
            if len(raw) != (right - left) * 2:
                raise FinalizeSourceChanged("finalize WAV changed while snapshotting")
            exact_digest = hashlib.sha256(raw).hexdigest()
            if start_sample_exact is not None and end_sample_exact is not None:
                offset = (int(start_sample_exact) - left) * 2
                length = (int(end_sample_exact) - int(start_sample_exact)) * 2
                exact_digest = hashlib.sha256(raw[offset:offset + length]).hexdigest()
            audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        after = os.fstat(descriptor)
        if _diarization_file_identity(before) != _diarization_file_identity(after):
            raise FinalizeSourceChanged("finalize audio source changed")
        return audio, exact_digest, total_samples, selected
    finally:
        os.close(descriptor)


def _exact_channel_sample_count(session: Path, channel: str) -> int:
    """Return a validated canonical sample count for exact replay jobs."""
    audio_path = _channel_audio_path(session, channel)
    if audio_path is None:
        raise RuntimeError("canonical replay audio is unavailable")
    if audio_path.suffix == ".pcm":
        size = audio_path.stat().st_size
        if size % 2:
            raise RuntimeError("canonical replay PCM is truncated")
        return size // 2
    import wave as _wave

    with _wave.open(str(audio_path), "rb") as handle:
        if (
            handle.getnchannels() != 1
            or handle.getsampwidth() != 2
            or handle.getframerate() != FINALIZE_SAMPLE_RATE
            or handle.getcomptype() != "NONE"
        ):
            raise RuntimeError("canonical replay WAV must be mono 16-bit PCM at 16 kHz")
        return handle.getnframes()


def _finalize_echo_endpoints(state: dict) -> tuple[int, int] | None:
    receipt = state.get("audio_seal_receipt")
    incarnation = state.get("recorder_incarnation")
    offsets = state.get("capture_end_offsets")
    if (
        not isinstance(receipt, dict) or receipt.get("version") != 1
        or receipt.get("session_id") != state.get("session_id")
        or not incarnation or receipt.get("recorder_incarnation") != incarnation
        or not isinstance(offsets, dict)
    ):
        return None
    ends = []
    for channel in ("mic", "system"):
        row = offsets.get(channel)
        if (
            not isinstance(row, dict) or row.get("status") != "acknowledged"
            or row.get("gap_events") != 0 or row.get("dropped_chunks") != 0
            or type(row.get("durable_end_sample")) is not int or row["durable_end_sample"] <= 0
        ):
            return None
        ends.append(row["durable_end_sample"])
    return ends[0], ends[1]


def _finalize_echo_inputs(
    descriptor: int, state: dict, audio, start: int, end: int,
    covered_system: list[tuple[int, int]], system_identity: tuple[int, ...],
) -> tuple[object, object, int] | None:
    """Snapshot Stage-1 inputs, excluding system audio with pending results."""
    import numpy as np

    endpoints = _finalize_echo_endpoints(state)
    if endpoints is None or end > min(endpoints):
        return None
    left = max(0, start - FINALIZE_ECHO_HISTORY_SAMPLES)
    sections = [(max(left, first), min(end, last)) for first, last in covered_system
                if first < end and last > left]
    if (
        not sections or end - left > FINALIZE_SNAPSHOT_MAX_SECONDS * FINALIZE_SAMPLE_RATE
        or _file_identity_at(descriptor, "system.pcm") != system_identity
    ):
        return None

    def read(channel):
        return _finalize_audio_snapshot_at(
            descriptor, state, channel, left / FINALIZE_SAMPLE_RATE,
            end / FINALIZE_SAMPLE_RATE, pad_sec=0.0,
            start_sample_exact=left, end_sample_exact=end,
        )

    mic, _, mic_count, mic_name = read("mic")
    system, _, system_count, system_name = read("system")
    if (
        mic_name != "mic.pcm" or system_name != "system.pcm"
        or (mic_count, system_count) != endpoints
        or _file_identity_at(descriptor, "system.pcm") != system_identity
        or mic is None or system is None or mic.size != system.size
        or not np.array_equal(mic[start - left:], audio)
    ):
        return None
    reference = np.zeros_like(system)
    for first, last in sections:
        reference[first - left:last - left] = system[first - left:last - left]
    return mic, reference, start - left


def _finalize_echo_view(mic, reference, history_samples: int, frame_samples: int):
    """Replay the existing aligned Stage-1 filter on a bounded decode view."""
    from echo import EchoGate

    gate = EchoGate()
    clean = mic.copy()
    for start in range(0, len(mic), frame_samples):
        end = start + frame_samples
        gate.note_system_audio(reference[start:end], start_sample=start)
        filtered = gate.clean_microphone_audio(mic[start:end], start_sample=start)
        if filtered is not None:
            clean[start:end] = filtered
    return clean[history_samples:]


def _journal():  # pragma: no cover - trivial accessor
    """The append-only journal primitives, owned by session_recovery.py.

    Imported lazily/by attribute rather than `import session_recovery`
    directly: main.py is normally executed as `__main__`, so this worker's
    `import main` is what puts the single bound instance of that module into
    `sys.modules` (see session_recovery's module docstring on
    `bind_main_module`).  Reaching it through main guarantees this process
    uses that same instance.
    """
    import main as sidecar_main

    return sidecar_main.session_recovery


def _resolve_pending_final(session: Path, job_id: str) -> None:
    """Retire one pending-final row.  Uses the same torn-tail-healing append
    the journal's other writers use (`session_recovery._append_journal_row`):
    an unfinished append here would otherwise fuse the NEXT resolution onto
    its line and hide it, and a hidden resolution means an already-committed
    utterance gets replayed and duplicated."""
    _journal()._append_pending_final_ownership_row(
        str(session),
        "pending_finals.done.jsonl",
        {"job_id": job_id, "resolved_at": time.time()},
    )


def _mark_pending_final_terminal(
    session: Path,
    job: dict,
    *,
    disposition: str,
    audio_sha256: str | None = None,
    reason: str | None = None,
    model_config_sha256: str | None = None,
    unsupported_language_proof: dict | None = None,
    recovery_utterance_id: str | None = None,
    mt_job_id: str | None = None,
) -> None:
    """Persist replacement/absence authority before a pending row retires."""
    left = job.get("audio_start_sample")
    right = job.get("audio_end_sample")
    if (
        not isinstance(left, int)
        or isinstance(left, bool)
        or not isinstance(right, int)
        or isinstance(right, bool)
        or right < left
    ):
        raise RuntimeError("pending-final terminal proof lacks exact bounds")
    row = {
        "event": (
            "pending_final_committed"
            if disposition == "committed"
            else "pending_final_terminal"
        ),
        "session_id": str(job.get("session_id") or ""),
        "job_id": str(job.get("job_id") or ""),
        "channel": str(job.get("channel") or ""),
        "audio_start_sample": left,
        "audio_end_sample": right,
        "disposition": disposition,
        "wall_time": time.time(),
    }
    if recovery_utterance_id is not None:
        row["recovery_utterance_id"] = recovery_utterance_id
    if mt_job_id is not None:
        row["mt_job_id"] = mt_job_id
    if audio_sha256 is not None:
        row["audio_sha256"] = audio_sha256
        row["evidence_version"] = 1
    if reason is not None:
        row["reason"] = reason
    if model_config_sha256 is not None:
        row["model_config_sha256"] = model_config_sha256
    if unsupported_language_proof is not None:
        row["language_evidence"] = unsupported_language_proof["language_evidence"]
        row["ko_en_mass_threshold"] = unsupported_language_proof["ko_en_mass_threshold"]
    _journal()._append_pending_final_ownership_row(str(session), "events.jsonl", row)


def _exact_audio_sha256(
    session: Path,
    channel: str,
    start_sample: int,
    end_sample: int,
) -> str:
    expected = (end_sample - start_sample) * 2
    with (session / f"{channel}.pcm").open("rb") as handle:
        handle.seek(start_sample * 2)
        raw = handle.read(expected)
    if len(raw) != expected:
        raise RuntimeError("exact pending-final audio is unavailable or short")
    return hashlib.sha256(raw).hexdigest()


def _mark_pending_final_asr_proof(
    session: Path,
    job: dict,
    *,
    text: str,
    language: str,
    direction: str,
    decoder_text: str = "",
    decision: str = "legacy_result",
    audio_sha256: str | None = None,
) -> None:
    lineage_fragment = asr_lineage.fragment(
        pending_final_job_id=str(job.get("job_id") or ""),
        fragment_id=str(job.get("utterance_id") or job.get("job_id") or ""),
        decoder_text=decoder_text,
        accepted_text=text,
        decision=decision,
    )
    row = {
        "event": "pending_final_asr_proof",
        "session_id": str(job.get("session_id") or ""),
        "job_id": str(job.get("job_id") or ""),
        "channel": str(job.get("channel") or ""),
        "audio_start_sample": job.get("audio_start_sample"),
        "audio_end_sample": job.get("audio_end_sample"),
        "text": text,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "audio_sha256": audio_sha256 or _exact_audio_sha256(
            session,
            str(job.get("channel") or ""),
            int(job.get("audio_start_sample")),
            int(job.get("audio_end_sample")),
        ),
        "language": language,
        "direction": direction,
        "decoder_text": lineage_fragment["decoder_text"],
        "asr_decision": lineage_fragment["decision"],
        "wall_time": time.time(),
    }
    _journal()._append_pending_final_ownership_row(str(session), "events.jsonl", row)


def _persist_pending_final_recovery_bundle(
    session: Path,
    job: dict,
    *,
    text: str,
    translation: str,
    language: str,
    direction: str,
) -> str:
    payload = {
        "text": text,
        "translation": translation,
        "language": language,
        "direction": direction,
    }
    digest = hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    _journal()._append_pending_final_ownership_row(
        str(session),
        "events.jsonl",
        {
            "event": "pending_final_recovery_bundle",
            "session_id": str(job.get("session_id") or ""),
            "job_id": str(job.get("job_id") or ""),
            "channel": str(job.get("channel") or ""),
            "audio_start_sample": job.get("audio_start_sample"),
            "audio_end_sample": job.get("audio_end_sample"),
            **payload,
            "bundle_sha256": digest,
            "wall_time": time.time(),
        },
    )
    return digest


# The durable marker each per-utterance commit step leaves in the session's
# append-only event ledger (DurableSessionRecorder._append_external_event).
FINALIZE_STEP_EVENTS = {
    "asr": "final_asr",
    "transcript": "authoritative_transcript",
    "mt": "authoritative_result",
}


def _committed_finalize_steps(session: Path) -> dict[str, set[str]]:
    """Rebuild which commit steps each utterance has already performed, by
    folding this session's own append-only event ledger.

    M2.004 (2026-08-02).  A finalize replay commits three separate durable
    writes per utterance (authoritative ASR, transcript line, manifest row),
    each advancing the session's artifact counters, and only THEN retires the
    pending-final row.  A process loss anywhere in between (the post-job
    runner is a child process the arbiter may terminate at any moment) leaves
    the row unresolved, so the next run replays a job that was already
    committed -- appending a duplicate transcript line and manifest row, and
    double-counting `artifact_status`, which is what made replay's outcome
    depend on where the previous attempt died rather than on the journal.
    Folding the ledger first makes each step's commit conditional on its own
    durable marker, so replaying converges on one identical state no matter
    how many times, or how far, an earlier attempt got.
    """
    by_event = {event: step for step, event in FINALIZE_STEP_EVENTS.items()}
    committed: dict[str, set[str]] = {step: set() for step in FINALIZE_STEP_EVENTS}
    for row in _journal()._iter_journal_rows(str(session / "events.jsonl")):
        step = by_event.get(row.get("event"))
        utterance_id = row.get("utterance_id")
        if step and utterance_id:
            committed[step].add(str(utterance_id))
    return committed


def _committed_pending_final_ids(session: Path) -> set[str]:
    return {
        str(row.get("job_id"))
        for row in _journal()._iter_journal_rows(str(session / "events.jsonl"))
        if row.get("event")
        in {
            "pending_final_committed",
            "pending_final_terminal",
        }
        and row.get("job_id")
    }


def _insufficient_replay_speech(audio, evidence, result, capture_gap: bool, *,
                                detected_speech=None) -> bool:
    """Withhold an unsupported forced decode for review, never certify silence."""
    import vad_silero
    from stt import _is_hallucination

    weak = evidence["reason"] == "low_voiced_energy" and evidence["voiced_ms"] == 0
    # A forced decode can invent a sentence in a short gap. Check the
    # detector above eight words/s, exempting replies of up to three words.
    text = result["text"].strip()
    words = len(text.split())
    fast_gap = False
    if capture_gap and words >= 4:
        import numpy as np
        # Long capture gaps can end in seconds of exact digital silence.
        # Padding cannot support extra words. Keep all PCM for Silero and
        # review, and count pauses inside the signal at their full duration.
        signal = np.trim_zeros(audio)
        samples = len(signal) if len(audio) - len(signal) >= FINALIZE_SAMPLE_RATE // 2 else len(audio)
        fast_gap = words * FINALIZE_SAMPLE_RATE > 8 * samples
    if not (weak or fast_gap) or not vad_silero.enabled():
        return False
    gate = vad_silero.get_gate()
    # The same job may already have measured this exact buffer for the loop
    # guard. Recheck availability/policy, and retry a failed detector verdict.
    seconds = None
    if gate.available:
        seconds = (detected_speech[1] if detected_speech is not None
                   and detected_speech[0] is gate and detected_speech[1] is not None
                   else gate.speech_seconds(audio))
    if seconds is None:
        return False
    if seconds == 0:
        return True
    # Only the original weak-energy check uses measured speech duration
    # instead of the full quiet range for confidence filtering.
    return weak and _is_hallucination(
        text, result.get("language") or "en", seconds, result.get("no_speech_prob"),
        result.get("avg_logprob"), audio_gate=evidence,
        loop_contaminated=result.get("loop_collapsed", False),
    )


def run_finalize(session: Path) -> None:
    """Serialize one finalize generation without retaining purge authority."""
    session = session.resolve()
    with session_lifecycle.exclusive_operation(session.name, "finalize"):
        descriptor, _identity, _state = _finalize_session_authority(session)
        os.close(descriptor)
        _run_finalize_exclusive(session)


def _run_finalize_exclusive(session: Path, *, segmented_reader=None) -> None:
    """RE_AUDIT_2026-07-27 P1 finding 4: replay every ASR/MT job that
    recovery found still pending in this session's crash journal (finding
    2's `pending_finals.jsonl`) instead of leaving `recoverable_work`
    sitting inert forever.

    Runs the SAME production STT decode (StreamingSTT.decode) and
    translation (translate.build_translator/translate_stream) the live
    pipeline uses, one utterance-sized audio span at a time, then appends
    through DurableSessionRecorder's existing "late external result" path
    (record_authoritative_asr / add_transcript / add_utterance) — which
    already correctly advances THIS sealed session's artifact_status /
    recoverable_work / lifecycle_state (see
    SidecarServer._note_external_artifact_result). No bespoke bookkeeping
    needed here beyond retiring each pending_finals row once handled.

    All-or-nothing per job: a job that fails to decode/translate raises
    (surfacing as a "failed" post-job — the same non-retried-automatically
    semantics summary/diarization already have on failure) rather than
    silently marking it resolved. Every job handled before a failure is
    still durably recorded — this is not all-or-nothing for the SESSION,
    only per utterance.

    M2.004: replay is idempotent per commit step. The session's own event
    ledger is folded first (`_committed_finalize_steps`) and each of the
    three durable writes is skipped if its marker is already there, so a run
    that died mid-job — or a whole run that died after committing but before
    retiring its journal row — converges on the same state instead of
    duplicating transcript lines, manifest rows, and artifact counters.

    R-3 (QA audit 2026-08-08, F-03): this job now drains BOTH durable
    journals, because they describe different stages of one pipeline.
    `pending_finals.jsonl` covers the ASR decode and is retired the moment
    ASR text is handed to MT admission; from there the utterance lives only
    in `deferred_jobs.jsonl` (`_replay_admitted_mt` below). Draining only the
    first is what left admitted-but-untranslated utterances showing "..."
    forever with nothing scheduled to finish them.
    """
    import main as sidecar_main

    session = session.resolve()
    session_id = session.name
    # Share verified PCM evidence while each stage still folds the current journals.
    audio_proofs = {}
    # One short admission lease captures exact journal authority and the
    # stable directory owner. Model calls happen only after this lease drops.
    with session_lifecycle.artifact_producer(session_id):
        session_descriptor, session_identity, _state = _finalize_session_authority(
            session
        )
        os.close(session_descriptor)
        # Stop may deliberately seal with an OPEN processing-liability interval
        # when a native writer fence or helper endpoint was not yet provable.
        try:
            spool_outcomes = (
                sidecar_main.session_recovery.reconcile_native_helper_spools(
                    str(session), session_id
                )
            )
        except Exception as exc:
            spool_outcomes = {
                "unknown": {
                    "present": True,
                    "verified": False,
                    "publication_blockers": [type(exc).__name__],
                }
            }
        blocked_spool_channels = {
            channel
            for channel, outcome in spool_outcomes.items()
            if channel in sidecar_main.DurableSessionRecorder.CHANNELS
            and outcome.get("present")
            and not outcome.get("verified")
        }
        eligible_interval_channels = (
            set()
            if "unknown" in spool_outcomes
            else set(sidecar_main.DurableSessionRecorder.CHANNELS)
            - blocked_spool_channels
        )
        sidecar_main.session_recovery.recover_open_capture_processing_intervals(
            str(session), session_id, eligible_channels=eligible_interval_channels,
            audio_proofs=audio_proofs,
        )
        remaining_open_liability = bool(
            sidecar_main.session_recovery._read_open_capture_processing_intervals(
                str(session)
            )
        )
        if (
            not remaining_open_liability
            and not blocked_spool_channels
            and "unknown" not in spool_outcomes
        ):
            # Prove archived silence before a failed decode can strand later ranges.
            sidecar_main.session_recovery._resolve_sealed_capture_silence(
                str(session), session_id, background=True, audio_proofs=audio_proofs,
            )
    # Journal folding can touch substantial retained history. It carries no
    # mutation authority, so do it after releasing the purge lease. Every job
    # is checked again against the retained directory identity and exact live
    # ownership row before model work or publication.
    ownership = sidecar_main.session_recovery._fold_pending_final_ownership(
        str(session), include_mt_completions=False, audio_proofs=audio_proofs,
    )
    pending = list(ownership["unresolved"])
    asr_proofs = dict(ownership["asr_proof_by_id"])
    delegated_by_pending = dict(ownership["delegated_by_pending"])
    recovery_bundles = dict(ownership["recovery_bundle_by_pending"])
    covered_system = None
    echo_system_identity = None
    if (
        get_config().aec_enabled
        and _finalize_echo_endpoints(_state) is not None
        and not remaining_open_liability and not blocked_spool_channels
        and "unknown" not in spool_outcomes
        and any(row.get("channel") == "mic"
                and str(row.get("utterance_id") or "").startswith("capture_prefix:")
                and row["job_id"] not in asr_proofs for row in pending)
    ):
        with session_lifecycle.artifact_producer(session_id):
            descriptor, _, _ = _finalize_session_authority(session, expected_identity=session_identity)
            try:
                echo_system_identity = _file_identity_at(descriptor, "system.pcm")
            finally:
                os.close(descriptor)
    committed = _committed_finalize_steps(session)
    if not pending:
        # R-3: an empty pending-final journal no longer means "nothing to do".
        # A finalize job is now ALSO scheduled for admitted MT work (see
        # session_recovery.outstanding_session_work), which has its own
        # journal and needs no ASR decode at all.
        _replay_admitted_mt(
            session, session_id, committed, session_identity=session_identity,
            allow_cooldown_deferral=not remaining_open_liability and not blocked_spool_channels,
        )
        with session_lifecycle.artifact_producer(session_id):
            descriptor, _identity, _state = _finalize_session_authority(
                session, expected_identity=session_identity
            )
            os.close(descriptor)
            _journal().reconcile_session_completion(str(session))
        if remaining_open_liability:
            raise RuntimeError(
                "capture processing liability remains open pending verified audio"
            )
        return
    # Only a replay that has audio to decode needs the speech stack.
    from stt import _collapse_periodic_words
    from translate import is_connection_error
    from vad import analyze_voiced_audio

    pending.sort(
        key=lambda job: (
            echo_system_identity is not None and job.get("channel") != "system",
            str(job.get("channel") or ""),
            int(job["audio_start_sample"])
            if job.get("audio_start_sample") is not None
            else float(job.get("audio_start") or 0.0),
        )
    )

    # Create each engine only when this replay reaches its stage.
    term = stt_engine = translator = None
    recorder = sidecar_main.DurableSessionRecorder()
    translation_outage: tuple[str, Exception] | None = None

    def _term_engine():
        nonlocal term
        if term is None:
            from terminology import TerminologyEngine

            term = TerminologyEngine()
        return term

    journal_prefixes = {}

    def check_pending(job):
        _finalize_exact_pending_job(
            session, job, audio_proofs=audio_proofs, journal_prefixes=journal_prefixes,
        )

    for index, job in enumerate(pending):
        job_id = job.get("job_id")
        if not job_id:
            continue
        delegated_mt_id = delegated_by_pending.get(str(job_id))
        if delegated_mt_id is not None and str(job_id) in asr_proofs:
            with session_lifecycle.artifact_producer(session_id):
                descriptor, _identity, _state = _finalize_session_authority(
                    session, expected_identity=session_identity
                )
                os.close(descriptor)
                check_pending(job)
                _mark_pending_final_terminal(
                    session, job, disposition="committed", mt_job_id=delegated_mt_id
                )
                _resolve_pending_final(session, str(job_id))
            continue
        channel = job.get("channel") or "mic"
        if job.get("session_id") != session_id:
            raise RuntimeError("finalize replay job identity is inconsistent")
        audio_start = float(job.get("audio_start") or 0.0)
        audio_end = float(job.get("audio_end") or audio_start)
        audio_start_sample = job.get("audio_start_sample")
        audio_end_sample = job.get("audio_end_sample")
        exact_job = (
            isinstance(audio_start_sample, int)
            and not isinstance(audio_start_sample, bool)
            and isinstance(audio_end_sample, int)
            and not isinstance(audio_end_sample, bool)
        )
        if exact_job:
            if audio_start_sample < 0 or audio_end_sample <= audio_start_sample:
                raise RuntimeError("exact pending-final bounds are invalid")
            audio_start = audio_start_sample / float(FINALIZE_SAMPLE_RATE)
            audio_end = audio_end_sample / float(FINALIZE_SAMPLE_RATE)
        utterance_id = job.get("utterance_id") or job_id
        capture_recovery_job = str(utterance_id).startswith("capture_prefix:")
        if capture_recovery_job and (
            audio_start_sample is None or audio_end_sample is None
        ):
            raise RuntimeError("capture recovery job is missing exact sample bounds")
        utt_id = (
            "utt_recovered_"
            + hashlib.sha256(str(job_id).encode("utf-8")).hexdigest()[:24]
        )

        if str(job_id) in recovery_bundles and all(
            utt_id in committed[step] for step in FINALIZE_STEP_EVENTS
        ):
            # Fully committed by an earlier attempt that was killed before it
            # could retire this row. Retire it now; do not decode again.
            with session_lifecycle.artifact_producer(session_id):
                descriptor, _identity, _state = _finalize_session_authority(
                    session, expected_identity=session_identity
                )
                os.close(descriptor)
                check_pending(job)
                _mark_pending_final_terminal(
                    session,
                    job,
                    disposition="committed",
                    recovery_utterance_id=utt_id,
                )
                _resolve_pending_final(session, job_id)
            continue

        proof = asr_proofs.get(str(job_id))
        bundle = recovery_bundles.get(str(job_id))
        audio = None
        audio_digest = None
        text = ""
        lang = ""
        direction = ""
        decoder_text = ""
        asr_decision = "legacy_result"
        lineage_available = False
        echo_inputs = None
        if (
            covered_system is None and echo_system_identity is not None
            and channel == "mic" and capture_recovery_job and exact_job and proof is None
        ):
            # System recovery has had a chance to commit. Check its durable
            # outputs once before using the reference on microphone audio.
            covered_system = _journal().read_system_echo_coverage(
                str(session), audio_proofs=audio_proofs,
            )
        # Capture the bounded audio bytes through an admitted directory
        # descriptor. The potentially expensive ASR/MT compute starts only
        # after this short lease releases, and later commits revalidate the
        # exact pending row and directory owner.
        with session_lifecycle.artifact_producer(session_id):
            descriptor, _identity, current_state = _finalize_session_authority(
                session, expected_identity=session_identity
            )
            try:
                check_pending(job)
                snapshot_audio, audio_digest, total_samples, _audio_name = (
                    _finalize_audio_snapshot_at(
                        descriptor,
                        current_state,
                        channel,
                        audio_start,
                        audio_end,
                        pad_sec=0.0 if exact_job else FINALIZE_PAD_SECONDS,
                        start_sample_exact=audio_start_sample,
                        end_sample_exact=audio_end_sample,
                        directory_path=session,
                        segmented_reader=segmented_reader,
                    )
                )
                if audio_digest is not None:
                    _ensure_finalize_generation_intent(
                        session,
                        job,
                        source_kind="pending_audio",
                        source_sha256=audio_digest,
                        journal_prefixes=journal_prefixes,
                    )
                if (
                    echo_system_identity is not None and covered_system
                    and capture_recovery_job and exact_job and channel == "mic"
                    and proof is None and snapshot_audio is not None and snapshot_audio.any()
                ):
                    echo_inputs = _finalize_echo_inputs(
                        descriptor, current_state, snapshot_audio, audio_start_sample,
                        audio_end_sample, covered_system, echo_system_identity,
                    )
            finally:
                os.close(descriptor)
        if exact_job and audio_end_sample > total_samples:
            raise RuntimeError(
                "exact pending-final audio is shorter than its durable range"
            )
        if proof is not None:
            text = str(proof.get("text") or "").strip()
            lang = str(proof.get("language") or "en")
            direction = str(
                proof.get("direction") or {"ko": "ko-en", "zh": "zh-en"}.get(lang, "en-ko")
            )
            if isinstance(proof.get("decoder_text"), str) and isinstance(
                proof.get("asr_decision"), str
            ):
                decoder_text = proof["decoder_text"]
                asr_decision = proof["asr_decision"]
                lineage_available = True
            if bundle is not None:
                text = str(bundle.get("text") or "")
                lang = str(bundle.get("language") or lang)
                direction = str(bundle.get("direction") or direction)
        else:
            audio = snapshot_audio
            if audio is None or not audio.size:
                if exact_job:
                    raise RuntimeError(
                        "exact pending-final audio is unavailable or empty"
                    )
                # Legacy float-only rows retain their historical behavior.
                _resolve_pending_final(session, job_id)
                continue

        if exact_job:
            if audio is not None and int(audio.size) != (
                audio_end_sample - audio_start_sample
            ):
                raise RuntimeError(
                    "exact pending-final audio length does not match bounds"
                )
            if audio_digest is None:
                raise RuntimeError("exact pending-final audio digest is unavailable")
            if proof is None and not bool(audio.any()):
                with session_lifecycle.artifact_producer(session_id):
                    descriptor, _identity, _state = _finalize_session_authority(
                        session, expected_identity=session_identity
                    )
                    os.close(descriptor)
                    check_pending(job)
                    _mark_pending_final_terminal(
                        session,
                        job,
                        disposition="proven_no_speech",
                        audio_sha256=audio_digest,
                        reason="digital_silence",
                    )
                    _resolve_pending_final(session, job_id)
                continue

        if proof is None:
            if echo_inputs is not None:
                audio = _finalize_echo_view(*echo_inputs, sidecar_main.CAPTURE_FRAME_SAMPLES)
            if stt_engine is None:
                from stt import StreamingSTT

                terms = _term_engine()
                stt_engine = StreamingSTT(
                    whisper_prompt=terms.get_whisper_prompt(), debug=False, term_engine=terms,
                    warm_model=False,
                )
            _apply_replay_language_evidence(stt_engine, session)
            stt_engine.reset()
            stt_engine.utterance = audio
            try:
                # Exact liability work must converge. Lightweight live VAD is
                # not absence authority, so force the offline authoritative
                # decode for every nonzero exact range.
                acoustic_evidence = analyze_voiced_audio(audio) if exact_job else None
                forced_gate = (
                    {
                        **acoustic_evidence,
                        "accepted": True,
                        "reason": "durable_liability_replay",
                    }
                    if acoustic_evidence is not None
                    else None
                )
                scope = contextlib.nullcontext()
                detected_speech = None
                quiet_gap = getattr(getattr(stt_engine, "_backend", None), "quiet_gap_scope", None)
                if capture_recovery_job and callable(quiet_gap) and len(audio) <= 2 * FINALIZE_SAMPLE_RATE:
                    import vad_silero
                    gate = vad_silero.get_gate() if vad_silero.enabled() else None
                    if gate is not None and gate.available:
                        detected_speech = (gate, gate.speech_seconds(audio))
                        if detected_speech[1] == 0:
                            scope = quiet_gap()
                with scope:
                    result = stt_engine.decode(final=True, audio_gate=forced_gate)
            except Exception as exc:
                raise RuntimeError(
                    f"finalize replay: ASR decode failed for job {job_id}: {exc}"
                ) from exc
            # StreamingSTT catches backend exceptions and returns an empty
            # decode_error result. That is still pending work, not a completed
            # empty observation that may retire the exact audio liability.
            if result.get("decode_error"):
                raise RuntimeError(
                    f"finalize replay: ASR decode failed for job {job_id}"
                )
            cut = result.get("_mixed_language_cut_sample")
            if exact_job and type(cut) is int and ":part:" not in job_id:
                with session_lifecycle.artifact_producer(session_id):
                    descriptor, _identity, _state = _finalize_session_authority(
                        session, expected_identity=session_identity
                    )
                    os.close(descriptor)
                    check_pending(job)
                    children = _journal().split_pending_final_for_recovery(
                        str(session), job_id, cut, audio_digest
                    )
                if children:
                    pending[index + 1:index + 1] = children
                    continue
            text = (result.get("text") or "").strip()
            lang = result.get("language") or "en"
            review_reason = result.get("drop_reason")
            if review_reason not in {
                "speech_language_uncertain", "speech_measurement_uncertain", "prompt_echo",
            }:
                review_reason = "authoritative_decode_empty"
            if text and exact_job and _insufficient_replay_speech(
                audio, acoustic_evidence, result, capture_recovery_job,
                detected_speech=detected_speech,
            ):
                text = ""
                review_reason = "insufficient_speech_evidence"
            if (
                sys.platform == "win32"
                and text and acoustic_evidence is not None
                and acoustic_evidence["reason"] == "low_voiced_energy"
            ):
                from windows_speech_evidence import no_speech_heard

                if no_speech_heard(audio):  # the audio stays, flagged for review
                    text = ""
                    review_reason = "insufficient_speech_evidence"
            direction = {"ko": "ko-en", "zh": "zh-en"}.get(lang, "en-ko")
            decoder_text = (
                result.get("decoder_text")
                if isinstance(result.get("decoder_text"), str)
                else ""
            )
            asr_decision = (
                result.get("asr_decision")
                if isinstance(result.get("asr_decision"), str)
                and result.get("asr_decision")
                else "legacy_result"
            )
            lineage_available = True
            if not text:
                if exact_job:
                    unsupported_proof = (
                        _journal()._unsupported_language_proof_fields(
                            result.get("lid_evidence"), result.get("third_language_gate")
                        )
                        if result.get("drop_reason") == "third_language_probability"
                        else None
                    )
                    if sys.platform == "win32" and unsupported_proof is None:
                        from windows_speech_evidence import proven_silent

                        if proven_silent(audio):  # the audio stays in the PCM
                            with session_lifecycle.artifact_producer(session_id):
                                descriptor, _identity, _state = _finalize_session_authority(
                                    session, expected_identity=session_identity
                                )
                                os.close(descriptor)
                                check_pending(job)
                                _mark_pending_final_terminal(
                                    session,
                                    job,
                                    disposition="proven_no_speech",
                                    audio_sha256=audio_digest,
                                    reason="low_energy_silence",
                                )
                                _resolve_pending_final(session, job_id)
                            continue
                    model_config_sha256 = hashlib.sha256(
                        json.dumps(
                            {
                                "engine": type(stt_engine).__name__,
                                "sample_rate": FINALIZE_SAMPLE_RATE,
                                "model": get_config().asr_model or "",
                            },
                            sort_keys=True,
                        ).encode("utf-8")
                    ).hexdigest()
                    with session_lifecycle.artifact_producer(session_id):
                        descriptor, _identity, _state = _finalize_session_authority(
                            session, expected_identity=session_identity
                        )
                        os.close(descriptor)
                        check_pending(job)
                        _mark_pending_final_terminal(
                            session,
                            job,
                            disposition="unsupported_language" if unsupported_proof else "untranscribed_audio",
                            audio_sha256=audio_digest,
                            reason="third_language_probability" if unsupported_proof else review_reason,
                            model_config_sha256=None if unsupported_proof else model_config_sha256,
                            unsupported_language_proof=unsupported_proof,
                        )
                        _resolve_pending_final(session, job_id)
                    continue
                with session_lifecycle.artifact_producer(session_id):
                    descriptor, _identity, _state = _finalize_session_authority(
                        session, expected_identity=session_identity
                    )
                    os.close(descriptor)
                    check_pending(job)
                    _resolve_pending_final(session, job_id)
                continue
            if exact_job:
                with session_lifecycle.artifact_producer(session_id):
                    descriptor, _identity, _state = _finalize_session_authority(
                        session, expected_identity=session_identity
                    )
                    os.close(descriptor)
                    check_pending(job)
                    _mark_pending_final_asr_proof(
                        session,
                        job,
                        text=text,
                        language=lang,
                        direction=direction,
                        decoder_text=decoder_text,
                        decision=asr_decision,
                        audio_sha256=audio_digest,
                    )
        # A subsecond decode can loop dozens of times and leave a plausible
        # fragment after collapse. Preserve the audio for review rather than
        # retrying translation of that residue on every finalize pass.
        if (
            exact_job and bundle is None and audio_end_sample - audio_start_sample < FINALIZE_SAMPLE_RATE
            and len(decoder_text.split()) >= 24
        ):
            words, collapsed = _collapse_periodic_words(decoder_text.split())
            if collapsed and len(words) <= 4:
                model_config_sha256 = hashlib.sha256(
                    json.dumps({
                        "model": get_config().asr_model or "",
                        "sample_rate": FINALIZE_SAMPLE_RATE,
                        "policy": "subsecond_decoder_loop",
                    }, sort_keys=True).encode("utf-8")
                ).hexdigest()
                with session_lifecycle.artifact_producer(session_id):
                    descriptor, _identity, _state = _finalize_session_authority(
                        session, expected_identity=session_identity
                    )
                    os.close(descriptor)
                    check_pending(job)
                    _mark_pending_final_terminal(
                        session, job,
                        disposition="untranscribed_audio",
                        audio_sha256=audio_digest,
                        reason="subsecond_decoder_loop",
                        model_config_sha256=model_config_sha256,
                    )
                    _resolve_pending_final(session, job_id)
                continue
        lineage = None
        lineage_digest = None
        if lineage_available:
            lineage = asr_lineage.build(
                fragments=[
                    asr_lineage.fragment(
                        pending_final_job_id=str(job_id),
                        fragment_id=str(utterance_id),
                        decoder_text=decoder_text,
                        accepted_text=text,
                        decision=asr_decision,
                    )
                ],
                asr_text=text,
                direction=direction,
            )
            lineage_digest = asr_lineage.digest(
                lineage, source_text=text, direction=direction
            )
        from translate import UNTRANSLATED_SENTINEL, is_untranslated_final

        untranslated_line = False
        if bundle is not None:
            translation = str(bundle.get("translation") or "")
            bundle_sha256 = str(bundle.get("bundle_sha256") or "")
            untranslated_line = translation == UNTRANSLATED_SENTINEL
        else:
            if translation_outage is not None:
                continue
            translation = ""
            try:
                if translator is None:
                    from translate import build_translator

                    translator = build_translator(
                        _term_engine(), translation_engine()
                    )
                for partial in translator.translate_stream(text, direction):
                    translation = partial
            except Exception as exc:
                if is_connection_error(exc):
                    # Later speech can still be proved without the translation service.
                    translation_outage = (job_id, exc)
                    continue
                raise RuntimeError(
                    f"finalize replay: translation failed for job {job_id}: {exc}"
                ) from exc
            if is_untranslated_final(text, translation, direction):
                # One sampled retry, then record the line as untranslated
                # (source text kept) so a single stubborn line can never hold
                # finalize, and every job behind it, open for the whole meeting.
                try:
                    retried = ""
                    for partial in translator.translate_stream(
                        text,
                        direction,
                        retry_temperature=sidecar_main.MT_REJECTION_RETRY_TEMPERATURE,
                    ):
                        retried = partial
                except Exception as exc:
                    if is_connection_error(exc):
                        translation_outage = (job_id, exc)
                        continue
                    raise RuntimeError(
                        f"finalize replay: translation failed for job {job_id}: {exc}"
                    ) from exc
                if is_untranslated_final(text, retried, direction):
                    translation = UNTRANSLATED_SENTINEL
                    untranslated_line = True
                else:
                    translation = retried
            with session_lifecycle.artifact_producer(session_id):
                descriptor, _identity, _state = _finalize_session_authority(
                    session, expected_identity=session_identity
                )
                os.close(descriptor)
                check_pending(job)
                bundle_sha256 = _persist_pending_final_recovery_bundle(
                    session,
                    job,
                    text=text,
                    translation=translation,
                    language=lang,
                    direction=direction,
                )

        # One exact short commit lease contains every canonical projection,
        # terminal proof and ownership retirement. A purge admitted while the
        # model ran therefore wins before any stale artifact can appear.
        with session_lifecycle.artifact_producer(session_id):
            descriptor, _identity, _state = _finalize_session_authority(
                session, expected_identity=session_identity
            )
            os.close(descriptor)
            check_pending(job)
            if utt_id not in committed["asr"]:
                recorder.record_authoritative_asr(
                {
                    "id": utt_id,
                    "channel": channel,
                    "language": lang,
                    "direction": direction,
                    "text": text,
                    "audio_start": audio_start,
                    "audio_end": audio_end,
                    "audio_start_sample": audio_start_sample,
                    "audio_end_sample": audio_end_sample,
                    "pending_final_job_id": job_id,
                    "pending_audio_start_sample": audio_start_sample,
                    "pending_audio_end_sample": audio_end_sample,
                    "recovery_bundle_sha256": bundle_sha256,
                    "asr_lineage": lineage,
                    "asr_lineage_digest": lineage_digest,
                },
                session_id=session_id,
                )
                committed["asr"].add(utt_id)
            if utt_id not in committed["transcript"]:
                recorder.add_transcript(
                sidecar_main.DEFAULT_SPEAKER,
                lang,
                text,
                translation,
                audio_start_sec=audio_start,
                audio_end_sec=audio_end,
                channel=channel,
                utt_id=utt_id,
                session_id=session_id,
                recovery_bundle_sha256=bundle_sha256,
                )
                committed["transcript"].add(utt_id)
            if utt_id not in committed["mt"]:
                recorder.add_utterance(
                {
                    "id": utt_id,
                    "session_id": session_id,
                    "channel": channel,
                    "speaker": sidecar_main.DEFAULT_SPEAKER,
                    "lang": lang,
                    "direction": direction,
                    "asr_text": text,
                    "asr_lineage_digest": lineage_digest,
                    "mt_text": translation,
                    "mt_untranslated": untranslated_line,
                    "audio_start": audio_start,
                    "audio_end": audio_end,
                    "recovered": True,
                    "wall_ts": recorder.recovered_wall_timestamp(_state.get("created_at"), audio_start) or "",
                    "recovery_bundle_sha256": bundle_sha256,
                }
                )
                committed["mt"].add(utt_id)
            _mark_pending_final_terminal(
                session, job, disposition="committed", recovery_utterance_id=utt_id
            )
            _resolve_pending_final(session, job_id)

    _replay_admitted_mt(
        session, session_id, committed, session_identity=session_identity,
        allow_inference=translation_outage is None,
    )
    # R-3: retract the deferral this replay was scheduled for, once (and only
    # once) both journals are actually drained. Without it a session whose
    # rows were all resolved elsewhere would commit nothing here, nothing
    # would recompute the ledger, and it would read `complete_degraded`
    # forever -- a new false alarm of exactly the kind R-9 removes.
    with session_lifecycle.artifact_producer(session_id):
        descriptor, _identity, _state = _finalize_session_authority(
            session, expected_identity=session_identity
        )
        os.close(descriptor)
        _journal().reconcile_session_completion(str(session))
    if translation_outage is not None:
        job_id, exc = translation_outage
        raise RuntimeError(
            f"finalize replay: translation failed for job {job_id}: {exc}"
        ) from exc
    if remaining_open_liability:
        raise RuntimeError(
            "capture processing liability remains open pending verified audio"
        )


def _mt_replay_workers() -> int:
    """Concurrent model calls while draining admitted MT after Stop. 2 matches
    the managed Ollama's OLLAMA_NUM_PARALLEL; MALBIT_REPLAY_MT_WORKERS=1 is the
    serial baseline."""
    try:
        return max(1, min(4, int(os.environ.get("MALBIT_REPLAY_MT_WORKERS", "2"))))
    except ValueError:
        return 2


def _start_mt_prefetch(rows: list[dict], *, allow_inference: bool) -> dict:
    """Translate the rows the replay loop will translate, a few at a time.

    Returns {job_id: Future[str]}. Only the model call runs here: the loop still
    validates, commits and retires every row in order, in the main thread, and
    a failed prefetch simply sends that row down the loop's own serial path
    (so every error, outage and rejection rule is unchanged). Each worker owns
    its translator, so the glossary protect -> translate -> restore of one line
    never shares state with another. Daemon threads: nothing to unwind if the
    loop stops early."""
    workers = _mt_replay_workers()
    if not allow_inference or workers < 2 or len(rows) < 2:
        return {}
    import queue
    from concurrent.futures import Future

    import main as sidecar_main
    import mt_identity
    from job_scheduler import JobSchedulerMixin

    jobs: queue.Queue = queue.Queue()
    futures: dict[str, Future] = {}
    for row in rows:
        job_id = str(row.get("job_id") or "")
        text = str(row.get("text") or "").strip()
        direction = str(row.get("direction") or "")
        try:
            rejections = JobSchedulerMixin.authoritative_mt_rejections(row)
            eligible = bool(
                job_id and text
                and direction in {"ko-en", "en-ko", "zh-en", "zh-ko"}
                and mt_identity.source_digest_matches(row)
                and rejections < sidecar_main.MT_REJECTION_LIMIT
                and JobSchedulerMixin.authoritative_mt_cooldown_until(row) is None
            )
        except Exception:
            eligible = False
        if eligible and job_id not in futures:
            future: Future = Future()
            futures[job_id] = future
            jobs.put((future, text, direction, rejections))

    # The first call is a probe: a model outage stops new inference in this
    # pass, so no second call starts until the first has come back, and a
    # connection failure cancels everything still queued.
    probed = threading.Event()
    outage = threading.Event()

    def work(is_probe: bool) -> None:
        from translate import is_connection_error

        translator = None
        try:
            if not is_probe:
                probed.wait()
            while True:
                try:
                    future, text, direction, rejections = jobs.get_nowait()
                except queue.Empty:
                    return
                if outage.is_set():
                    future.cancel()
                    continue
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    if translator is None:
                        from terminology import TerminologyEngine
                        from translate import build_translator

                        translator = build_translator(TerminologyEngine(), translation_engine())
                    out = ""
                    for partial in translator.translate_stream(
                        text,
                        direction,
                        **(
                            {"retry_temperature": sidecar_main.MT_REJECTION_RETRY_TEMPERATURE}
                            if rejections >= 1
                            else {}
                        ),
                    ):
                        out = partial
                    future.set_result(out)
                except BaseException as exc:  # the loop's serial path reports it
                    if is_connection_error(exc):
                        outage.set()
                    future.set_exception(exc)
                finally:
                    probed.set()
        finally:
            probed.set()

    for index in range(min(workers, len(futures))):
        threading.Thread(
            target=work, args=(index == 0,),
            name=f"malbit-replay-mt-{index}", daemon=True,
        ).start()
    return futures


def _replay_admitted_mt(
    session: Path,
    session_id: str,
    committed: dict[str, set[str]],
    *,
    session_identity: tuple[int, int, int],
    allow_inference: bool = True,
    allow_cooldown_deferral: bool = False,
) -> None:
    """R-3 (2026-08-08 audit, F-03): deliver every MT job this session admitted
    and never finished.

    `pending_finals.jsonl` describes an utterance only up to the point its ASR
    text is handed to MT admission; main.py retires the row there. After that
    the utterance exists durably ONLY as a row in `deferred_jobs.jsonl`, and
    the sole drainer of that journal (`claim_authoritative_mt`) runs inside a
    `while self.recording:` loop -- so an utterance whose translation was
    admitted and then abandoned (validator retry outliving the session, a
    kill, an Ollama outage at seal time) waited for the user to start a NEW
    meeting before anything looked at it again. The measured E2E run had 5 of
    70 utterances stuck exactly there, showing "..." forever.

    This is the convergence path. It needs no Whisper: `stage_authoritative_mt`
    FROZE the source text and direction in the row (M2.002) and bound them
    with a digest, so replay translates precisely what the session admitted,
    or refuses. Idempotent per utterance against the session's own event
    ledger, and each row is retired through the same `deferred_jobs.done.jsonl`
    marker the live path writes.

    A model outage stops new inference in this pass. Already selected
    results remain publishable before raising the original failure.
    """
    import authoritative_result
    from job_scheduler import JobSchedulerMixin
    import mt_identity
    import main as sidecar_main
    import terminal_delivery
    from translate import UNTRANSLATED_SENTINEL, is_connection_error

    journal = _journal()
    # The append journals are bounded but may be large. Read/fold them without
    # purge authority; the following lease revalidates the directory owner and
    # every selected row before either model work or mutation.
    ownership = journal._fold_pending_final_ownership(str(session))
    pending_final_count = len(ownership["unresolved"])
    rows = ownership["unresolved_mt"]
    del ownership
    if not rows:
        return
    with session_lifecycle.artifact_producer(session_id):
        descriptor, _identity, admitted_state = _finalize_session_authority(
            session, expected_identity=session_identity
        )
        os.close(descriptor)
        try:
            stored_baseline = authoritative_result.stored_projection_baselines(
                session, session_id=session_id
            )
            if stored_baseline is None:
                artifacts = admitted_state["artifact_status"]
                stored_baseline = (
                    int(artifacts["transcript"]["completed"]),
                    int(artifacts["mt"]["completed"]),
                )
            transcript_baseline, mt_baseline = stored_baseline
        except (
            OSError,
            KeyError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
            authoritative_result.AuthoritativeResultError,
        ) as exc:
            raise journal.SessionPersistenceError(
                "admitted MT artifact baseline is unavailable"
            ) from exc

    recorder = sidecar_main.DurableSessionRecorder()
    translator = None

    def sync_artifact(job_id: str, artifact: str) -> None:
        transcript_target, mt_target = authoritative_result.projection_counts(
            session, session_id=session_id
        )
        target = transcript_target if artifact == "transcript" else mt_target
        while True:
            current_state = json.loads(
                (session / "session.json").read_text(encoding="utf-8")
            )
            current = int(current_state["artifact_status"][artifact]["completed"])
            if current >= target:
                return
            recorder._note_external_artifact_result(
                session_id,
                artifact,
                f"result:{job_id}:{artifact}:{current}",
            )

    def ensure_event(row: dict, event: str, result: dict) -> None:
        job_id = str(row["job_id"])
        manifest_sha256 = (
            result["manifest_sha256"] if event == "authoritative_result" else None
        )
        payload = {
            "utterance_id": result["utterance_id"],
            "mt_job_id": job_id,
            "result_bundle_sha256": result["bundle_sha256"],
            "late_result": True,
        }
        if manifest_sha256 is not None:
            payload["manifest_sha256"] = manifest_sha256
        authoritative_result.ensure_result_event(
            session,
            session_id=session_id,
            job_id=job_id,
            source_text=str(row["text"]),
            direction=str(row["direction"]),
            event=event,
            result_bundle_sha256=result["bundle_sha256"],
            manifest_sha256=manifest_sha256,
            append_event=lambda: recorder._append_external_event(
                session_id, event, payload
            ),
        )

    first_untranslated_job_id = None
    untranslated_count = 0
    translation_outage = None
    cooling = []
    prefetched = _start_mt_prefetch(rows, allow_inference=allow_inference)
    for row in rows:
        job_id = str(row.get("job_id") or "")
        if not job_id:
            raise journal.SessionPersistenceError("admitted MT job identity is missing")
        text = str(row.get("text") or "").strip()
        if not text:
            raise journal.SessionPersistenceError(
                "admitted MT job has no authoritative source text"
            )
        if not mt_identity.source_digest_matches(row):
            raise journal.SessionPersistenceError(
                "admitted MT job source digest is invalid"
            )
        direction = str(row.get("direction") or "")
        if direction not in {"ko-en", "en-ko", "zh-en", "zh-ko"}:
            raise journal.SessionPersistenceError(
                "admitted MT job direction is invalid"
            )
        lang = direction.split("-", 1)[0]
        utt_id = f"utt_{row.get('id')}"
        with session_lifecycle.artifact_producer(session_id):
            descriptor, _identity, _state = _finalize_session_authority(
                session, expected_identity=session_identity
            )
            os.close(descriptor)
            _finalize_exact_mt_job(session, row)
            _ensure_finalize_generation_intent(
                session,
                row,
                source_kind="admitted_mt",
                source_sha256=str(row["source_digest"]),
            )
            try:
                result = authoritative_result.load_result(
                    session,
                    session_id=session_id,
                    job_id=job_id,
                    source_text=text,
                    direction=direction,
                )
            except authoritative_result.AuthoritativeResultError as exc:
                raise journal.SessionPersistenceError(str(exc)) from exc

        # Pre-contract sessions may already contain legacy projections from a
        # version that had no result authority. Preserve that explicit upgrade
        # compatibility without letting an id-only marker retire a v1 row.
        if (
            result is None
            and row.get("completion_contract") is None
            and utt_id in committed["mt"]
            and utt_id in committed["transcript"]
        ):
            with session_lifecycle.artifact_producer(session_id):
                descriptor, _identity, _state = _finalize_session_authority(
                    session, expected_identity=session_identity
                )
                os.close(descriptor)
                _finalize_exact_mt_job(session, row)
                journal.resolve_admitted_mt(
                    str(session), job_id, outcome="legacy_result"
                )
                JobSchedulerMixin.clear_authoritative_mt_failure(row)
            continue

        channel = row.get("channel") or "mic"
        audio_start = float(row.get("audio_start") or 0.0)
        audio_end = float(row.get("audio_end") or audio_start)
        speaker = row.get("speaker") or sidecar_main.DEFAULT_SPEAKER
        # A row the validators have rejected MT_REJECTION_LIMIT times is
        # retired as "needs review": the untranslated marker is its result.
        # That needs neither the model nor a healthy engine, so it is decided
        # before the outage/cooldown gates below.
        needs_review = False
        if result is None:
            rejections = JobSchedulerMixin.authoritative_mt_rejections(row)
            translation = ""
            if rejections >= sidecar_main.MT_REJECTION_LIMIT:
                needs_review = True
                translation = UNTRANSLATED_SENTINEL
            elif not allow_inference or translation_outage is not None:
                untranslated_count += 1
                continue
            if not needs_review:
                retry_at = JobSchedulerMixin.authoritative_mt_cooldown_until(row)
                if retry_at is not None:
                    cooling.append(retry_at)
                    first_untranslated_job_id = first_untranslated_job_id or job_id
                    untranslated_count += 1
                    continue
                ahead = prefetched.pop(job_id, None)
                ahead_text = ""
                try:
                    ahead_text = ahead.result() if ahead is not None else ""
                except concurrent.futures.CancelledError:
                    pass  # queued behind an outage; the gate above already holds
                except Exception as exc:
                    if is_connection_error(exc):
                        # The prefetch already met the outage: same stop as the
                        # serial path, without asking the model again.
                        translation_outage = (
                            RuntimeError(
                                f"finalize replay: admitted MT job {job_id} could not "
                                f"be translated: {exc}"
                            ),
                            exc,
                        )
                        untranslated_count += 1
                        continue
                    # Anything else: the serial path below reports the real failure.
                try:
                    if translator is None and not ahead_text:
                        from terminology import TerminologyEngine
                        from translate import build_translator

                        translator = build_translator(TerminologyEngine(), translation_engine())
                    # The model is deterministic at temperature 0: a row already
                    # rejected once is retried with a sampled strict attempt.
                    for partial in (
                        [ahead_text] if ahead_text else translator.translate_stream(
                            text,
                            direction,
                            **(
                                {"retry_temperature": sidecar_main.MT_REJECTION_RETRY_TEMPERATURE}
                                if rejections >= 1
                                else {}
                            ),
                        )
                    ):
                        translation = partial
                except Exception as exc:
                    failure = RuntimeError(
                        f"finalize replay: admitted MT job {job_id} could not be "
                        f"translated: {exc}"
                    )
                    if not is_connection_error(exc):
                        raise failure from exc
                    translation_outage = (failure, exc)
                    untranslated_count += 1
                    continue
                from translate import is_untranslated_final

                if is_untranslated_final(text, translation, direction):
                    if rejections + 1 >= sidecar_main.MT_REJECTION_LIMIT:
                        needs_review = True
                        translation = UNTRANSLATED_SENTINEL
                    else:
                        with session_lifecycle.artifact_producer(session_id):
                            descriptor, _identity, _state = _finalize_session_authority(
                                session, expected_identity=session_identity
                            )
                            os.close(descriptor)
                            _finalize_exact_mt_job(session, row)
                            failure = JobSchedulerMixin.note_authoritative_mt_failure({**row, "_mt_rejected_output": True})
                        if failure and failure["cooldown_until"] > time.time():
                            cooling.append(failure["cooldown_until"])
                        first_untranslated_job_id = first_untranslated_job_id or job_id
                        untranslated_count += 1
                        continue
            with session_lifecycle.artifact_producer(session_id):
                descriptor, _identity, _state = _finalize_session_authority(
                    session, expected_identity=session_identity
                )
                os.close(descriptor)
                _finalize_exact_mt_job(session, row)
                try:
                    result = authoritative_result.begin_result(
                        session,
                        session_id=session_id,
                        job_id=job_id,
                        utterance_id=utt_id,
                        source_text=text,
                        direction=direction,
                        translation=translation,
                        speaker=speaker,
                        language=lang,
                        baseline_transcript_completed=transcript_baseline,
                        baseline_mt_completed=mt_baseline,
                    )
                except authoritative_result.AuthoritativeResultError as exc:
                    raise journal.SessionPersistenceError(str(exc)) from exc
        translation = str(result["translation"])
        # Also true for a needs-review result committed before a crash.
        needs_review = needs_review or translation == UNTRANSLATED_SENTINEL
        manifest_record = {
            "id": utt_id,
            "session_id": session_id,
            "channel": channel,
            "speaker": speaker,
            "lang": lang,
            "direction": direction,
            "asr_text": text,
            "asr_lineage_digest": row.get("asr_lineage_digest"),
            "mt_text": translation,
            "mt_untranslated": needs_review,
            "audio_start": audio_start,
            "audio_end": audio_end,
            "audio_filepath": None,
            "recovered": True,
            "backlog": True,
        }
        with session_lifecycle.artifact_producer(session_id):
            descriptor, _identity, _state = _finalize_session_authority(
                session, expected_identity=session_identity
            )
            os.close(descriptor)
            _finalize_exact_mt_job(session, row)
            try:
                result = authoritative_result.finish_result(
                    session,
                    session_id=session_id,
                    job_id=job_id,
                    source_text=text,
                    direction=direction,
                    manifest_record=manifest_record,
                )
            except authoritative_result.AuthoritativeResultError as exc:
                raise journal.SessionPersistenceError(str(exc)) from exc
            ensure_event(row, "authoritative_transcript", result)
            sync_artifact(job_id, "transcript")
            ensure_event(row, "authoritative_result", result)
            sync_artifact(job_id, "mt")
            committed["transcript"].add(utt_id)
            committed["mt"].add(utt_id)
            proof = authoritative_result.verified_completion_binding(
                session,
                session_id=session_id,
                job_id=job_id,
                source_text=text,
                direction=direction,
            )
            if proof is None:
                raise journal.SessionPersistenceError(
                    "admitted MT result projections are not exact"
                )
            try:
                if not needs_review:  # nothing to replay to the HUD
                    terminal_delivery.enqueue_translation_result(session, result=result)
            except terminal_delivery.TerminalDeliveryError as exc:
                raise journal.SessionPersistenceError(
                    "terminal translation replay could not be committed"
                ) from exc
            if row.get("completion_contract") == (
                journal.AUTHORITATIVE_RESULT_COMPLETION_CONTRACT
            ):
                journal.resolve_admitted_mt(
                    str(session),
                    job_id,
                    result_bundle_sha256=proof["result_bundle_sha256"],
                    manifest_sha256=proof["manifest_sha256"],
                    outcome="authoritative_result",
                )
            else:
                journal.resolve_admitted_mt(
                    str(session), job_id, outcome="legacy_result"
                )
            JobSchedulerMixin.clear_authoritative_mt_failure(row)

    if translation_outage is not None or first_untranslated_job_id is not None:
        if translation_outage is not None:
            error, cause = translation_outage
        else:
            cause = None
            error = RuntimeError(
                f"finalize replay: admitted MT job {first_untranslated_job_id} remained "
                "untranslated; retry is still outstanding"
            )
            if allow_cooldown_deferral and cooling and len(cooling) == untranslated_count:
                error = FinalizeTranslationCooling(str(error), min(cooling))
        counts = admitted_state.get("record_incomplete_counts") or {}
        if (
            counts.get("pending_final_jobs") != pending_final_count
            or counts.get("admitted_mt_jobs") != untranslated_count
        ):
            # Earlier jobs may have retired even though a translation failed.
            with session_lifecycle.artifact_producer(session_id):
                descriptor, _identity, _state = _finalize_session_authority(
                    session, expected_identity=session_identity
                )
                os.close(descriptor)
                try:
                    journal.reconcile_session_completion(str(session))
                except (OSError, journal.SessionPersistenceError) as exc:
                    error.add_note(f"Session completion refresh failed: {type(exc).__name__}")
        raise error from cause


def _minutes_assert_bounded_json_text(text: str, *, source: str) -> None:
    depth = 0
    nodes = 0
    in_string = False
    escaped = False
    for character in text:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            nodes += 1
            if depth > MINUTES_JSON_MAX_DEPTH or nodes > MINUTES_JSON_MAX_NODES:
                raise RuntimeError(f"minutes {source} exceeds JSON structure bounds")
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise RuntimeError(f"minutes {source} has invalid JSON structure")
        elif character in ",:":
            nodes += 1
            if nodes > MINUTES_JSON_MAX_NODES:
                raise RuntimeError(f"minutes {source} exceeds JSON structure bounds")
    if in_string or depth != 0:
        raise RuntimeError(f"minutes {source} has invalid JSON structure")


def _minutes_validate_utterance_jsonl(raw: bytes) -> None:
    """Validate each bounded JSONL row as an unambiguous source object."""
    from bounded_authority_json import decode_source_object
    from output_budget_errors import OutputBudgetRefused

    for line_number, raw_line in enumerate(raw.splitlines(), start=1):
        if not raw_line.strip():
            continue
        if len(raw_line) > 4 * 1024 * 1024:
            raise MinutesPublicationCorrupt(
                f"minutes utterance row {line_number} exceeds its byte bound")
        try:
            decode_source_object(raw_line)
        except (UnicodeError, OutputBudgetRefused) as exc:
            raise MinutesPublicationCorrupt(
                f"minutes utterance row {line_number} is corrupt") from exc


def _minutes_read_regular_at(
    directory_descriptor: int, name: str, *, required: bool,
) -> tuple[bytes, tuple[int, ...]] | None:
    flags = (
        os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(name, flags, dir_fd=directory_descriptor)
    except FileNotFoundError:
        if required:
            raise RuntimeError(f"minutes source {name} is missing") from None
        return None
    except OSError as exc:
        raise RuntimeError(f"minutes source {name} is unavailable") from exc
    try:
        before = os.fstat(descriptor)
        limit = MINUTES_SOURCE_LIMITS[name]
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                or before.st_uid != os.geteuid() or before.st_mode & 0o077
                or before.st_size > limit):
            raise RuntimeError(f"minutes source {name} is unsafe or oversized")
        chunks = []
        total = 0
        while chunk := os.read(descriptor, min(1024 * 1024, limit + 1 - total)):
            total += len(chunk)
            if total > limit:
                raise RuntimeError(f"minutes source {name} is oversized")
            chunks.append(chunk)
        after = os.fstat(descriptor)
        def identity_of(value):
            return (
                value.st_dev, value.st_ino, value.st_mode, value.st_size,
                value.st_mtime_ns, value.st_ctime_ns, value.st_nlink,
                value.st_uid,
            )

        identity = identity_of(after)
        if (identity_of(before) != identity
                or total != after.st_size):
            raise MinutesSourceChanged(
                f"minutes source {name} changed while snapshotting")
        return b"".join(chunks), identity
    finally:
        os.close(descriptor)


def _minutes_secure_snapshot(
    session: Path, *, expected_directory: tuple[int, int, int] | None = None,
) -> tuple[tuple[int, int, int], str, str, str | None, str, str, object, dict, bool, int]:
    try:
        directory_descriptor = os.open(
            session,
            os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
    except OSError as exc:
        raise RuntimeError("minutes session directory is unavailable") from exc
    try:
        directory_metadata = os.fstat(directory_descriptor)
        if (not stat.S_ISDIR(directory_metadata.st_mode)
                or directory_metadata.st_uid != os.geteuid()
                or directory_metadata.st_mode & 0o022):
            raise RuntimeError("minutes session directory is not private and owned")
        directory_identity = _diarization_directory_identity(directory_metadata)
        if expected_directory is not None and directory_identity != expected_directory:
            raise MinutesSourceChanged("minutes session directory identity changed")

        state_row = _minutes_read_regular_at(
            directory_descriptor, "session.json", required=True)
        assert state_row is not None
        state_raw = state_row[0]
        try:
            state_text = state_raw.decode("utf-8")
            _minutes_assert_bounded_json_text(state_text, source="session.json")
            state = json.loads(state_text)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise RuntimeError("minutes session authority is unavailable") from exc
        if not isinstance(state, dict):
            raise RuntimeError("minutes session authority is unavailable")
        session_id = session.name
        if state.get("session_id") != session_id:
            raise RuntimeError("minutes session identity does not match its directory")
        from storage_v3 import summary_choice_ready
        if not summary_choice_ready(state):
            raise MinutesNotEligible("meeting summary must resolve before creating minutes")
        review = (state.get("record_incomplete_counts") or {}).get("review_required", 0)
        if type(review) is not int or review < 0:
            raise RuntimeError("invalid minutes audio review count")
        if (state.get("post_jobs") or {}).get("minutes") != "deferred":
            raise MinutesNotEligible(
                "minutes is not deferred for this session identity")

        source_name = "transcript.txt"
        manifest_row = _minutes_read_regular_at(
            directory_descriptor, "archive_manifest.json", required=False)
        if manifest_row is not None:
            try:
                manifest_text = manifest_row[0].decode("utf-8")
                _minutes_assert_bounded_json_text(
                    manifest_text, source="archive_manifest.json")
                manifest = json.loads(manifest_text)
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
                manifest = None
            archive_row = _minutes_read_regular_at(
                directory_descriptor, "transcript_archive.txt", required=False)
            if isinstance(manifest, dict) and archive_row is not None:
                schema_version = manifest.get("schema_version")
                utterance_count = manifest.get("utterance_count")
                rows = manifest.get("utterances")
                if (type(schema_version) is int and schema_version == 1
                        and isinstance(utterance_count, int)
                        and not isinstance(utterance_count, bool)
                        and utterance_count >= 0 and isinstance(rows, list)
                        and len(rows) == utterance_count
                        and all(isinstance(row, dict) for row in rows)
                        and manifest_row[1][4] >= archive_row[1][4]):
                    source_name = "transcript_archive.txt"
                    transcript_raw = archive_row[0]
                    transcript_identity = archive_row[1]
                else:
                    transcript_raw = None
            else:
                transcript_raw = None
        else:
            transcript_raw = None
        if source_name == "transcript.txt":
            live_row = _minutes_read_regular_at(
                directory_descriptor, "transcript.txt", required=True)
            assert live_row is not None
            transcript_raw = live_row[0]
            transcript_identity = live_row[1]
        assert transcript_raw is not None
        try:
            transcript_text = transcript_raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RuntimeError("minutes transcript source is unavailable") from exc

        utterances_row = _minutes_read_regular_at(
            directory_descriptor, "utterances.jsonl", required=False)
        utterances_raw = utterances_row[0] if utterances_row is not None else None
        try:
            if utterances_raw:
                _minutes_validate_utterance_jsonl(utterances_raw)
            utterances_text = utterances_raw.decode("utf-8") if utterances_raw else ""
        except UnicodeDecodeError as exc:
            raise RuntimeError("minutes utterance source is unavailable") from exc

        # The whole-recording text, when the full_retranscribe job produced a
        # valid one, replaces the live text as the minutes source. Absent or
        # unusable: the live text above is used unchanged.
        import full_retranscribe

        full_row = _minutes_read_regular_at(
            directory_descriptor, full_retranscribe.FULL_TRANSCRIPT_NAME, required=False)
        rendered = (
            full_retranscribe.render_for_documents(
                session, full_row[0], live_text=utterances_text,
                require_korean_translation=True,
            )
            if full_row is not None else None
        )
        if rendered is not None:
            # Digests follow the rendered text (which already folds in the
            # live speaker labels), so a finalize that keeps appending live
            # rows does not look like a changed source, and it is not a draft.
            full_transcript, full_utterances, full_raw = rendered
            return (
                directory_identity,
                full_retranscribe.FULL_TRANSCRIPT_NAME,
                full_retranscribe.document_source_digest(full_raw, full_transcript),
                hashlib.sha256(full_utterances.encode("utf-8")).hexdigest(),
                full_transcript,
                full_utterances,
                state.get("created_at"),
                {full_retranscribe.FULL_TRANSCRIPT_NAME: list(full_row[1]),
                 "utterances.jsonl": None},
                False, review,
            )
        return (
            directory_identity,
            source_name,
            hashlib.sha256(transcript_raw).hexdigest(),
            hashlib.sha256(utterances_raw).hexdigest()
            if utterances_raw is not None else None,
            transcript_text,
            utterances_text,
            state.get("created_at"),
            {
                source_name: list(transcript_identity),
                "utterances.jsonl": (
                    list(utterances_row[1]) if utterances_row is not None else None
                ),
            },
            # Finalize is still replaying: this snapshot is a draft input.
            (state.get("post_jobs") or {}).get("finalize") == "deferred", review,
        )
    finally:
        os.close(directory_descriptor)


def _minutes_revalidate_exact(
    session: Path,
    directory_identity: tuple[int, int, int],
    authority: dict,
) -> None:
    try:
        (
            current_directory,
            source_name,
            source_digest,
            utterances_digest,
            _transcript,
            _utterances,
            created_at,
            identities,
            _partial, review,
        ) = _minutes_secure_snapshot(
            session, expected_directory=directory_identity)
    except MinutesPublicationCorrupt as exc:
        raise MinutesSourceChanged(
            "minutes source changed during inference or publication") from exc
    if (
        authority.get("partial") is True
        and source_name == authority["transcript_filename"] == "transcript.txt"
        and current_directory == directory_identity
        and created_at == authority["created_at"]
    ):
        # A draft built from the live transcript while finalize keeps appending
        # to it: the in-memory snapshot is immutable and the document says it
        # is a draft, so byte-exact growth is expected. The one refresh after
        # finalize completes re-reads everything exactly.
        return
    if (
        current_directory != directory_identity
        or source_name != authority["transcript_filename"]
        or source_digest != authority["transcript_sha256"]
        or utterances_digest != authority["utterances_sha256"]
        or created_at != authority["created_at"]
        or review != authority.get("review_required", 0)
        or identities != authority["source_identities"]
    ):
        raise MinutesSourceChanged("minutes source changed during inference or publication")


def run_minutes(session: Path) -> None:
    lexical = Path(os.path.abspath(os.fspath(session)))
    try:
        metadata = os.lstat(lexical)
    except OSError as exc:
        raise RuntimeError("minutes session directory is unavailable") from exc
    if not stat.S_ISDIR(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
        raise RuntimeError("minutes session path is aliased or unsafe")
    if os.name == "nt":
        # No uid or mode: 0o700 here means the owner and every allow ACE are
        # this user, SYSTEM or Administrators.
        import windows_capture_os

        observed = windows_capture_os.stat(lexical, follow_symlinks=False)
        foreign = stat.S_IMODE(observed.st_mode) != 0o700
    else:
        effective_uid = getattr(os, "geteuid", None)
        if not callable(effective_uid):
            raise RuntimeError("minutes platform authority unavailable")
        foreign = metadata.st_uid != effective_uid() or bool(metadata.st_mode & 0o022)
    if foreign or os.path.realpath(lexical) != os.fspath(lexical):
        raise RuntimeError("minutes session path is aliased or unsafe")
    with session_lifecycle.exclusive_operation(
        lexical.name, "minutes-publication", timeout=10.0,
    ):
        try:
            _run_minutes_exclusive(lexical)
        except Exception as exc:
            import minutes as minutes_mod

            if isinstance(exc, minutes_mod.MinutesPublicationCorrupt):
                raise MinutesPublicationCorrupt(str(exc)) from exc
            if isinstance(exc, minutes_mod.MinutesRetryable):
                raise MinutesRetryable(str(exc)) from exc
            raise


def _run_minutes_exclusive(session: Path) -> None:
    from full_retranscribe import FULL_TRANSCRIPT_NAME
    import minutes as minutes_mod
    import session_store_v3

    session_id = session.name
    with session_lifecycle.artifact_producer(session_id):
        session_store_v3.remediate_legacy_session_permissions(str(session), recursive=False)
        (directory_identity, source_name, source_digest, utterances_digest,
         transcript_text, utterances_text, created_at, source_identities,
         partial, review) = _minutes_secure_snapshot(session)
        meeting_date = minutes_mod.meeting_date_from_authority(created_at, session_id)
        authority = {
            "session_id": session_id,
            "transcript_filename": source_name,
            "transcript_sha256": source_digest,
            "utterances_sha256": utterances_digest,
            "created_at": created_at,
            "model": minutes_mod.MINUTES_MODEL,
            "model_digest": get_startup_context().models.llm_digest or "unknown",
            "source_identities": source_identities,
            "session_directory_identity": list(directory_identity),
            "partial": partial,
            "review_required": review,
        }
        # A committed draft is superseded in place, not duplicated: remember
        # its document names before recovery retires the stale status.
        prior = minutes_mod._read_minutes_status(str(session))
        replace_paths = (
            (prior["docx_path"], prior["bilingual_docx_path"])
            if isinstance(prior, dict) and prior.get("partial") is True
            and prior.get("status") in ("complete", "refresh_pending")
            and isinstance(prior.get("docx_path"), str)
            and isinstance(prior.get("bilingual_docx_path"), str)
            else None
        )
        if minutes_mod.recover_committed_minutes(str(session), authority) is not None:
            return
        # Minutes extracted during the meeting (rolling_minutes.py), when saved
        # for this session: the model then only sees what they do not cover.
        import rolling_minutes
        # Recovered rows have their own citation positions. Keep their
        # extraction and later citation reconstruction on the same map.
        rolling = (rolling_minutes.RollingMinutes.load(str(session))
                   if rolling_minutes.ROLLING_MINUTES and source_name != FULL_TRANSCRIPT_NAME
                   else None)

    computation = minutes_mod.compute_minutes_snapshot(
        transcript_text, utterances_text=utterances_text, meeting_date=meeting_date,
        **({"partial": True} if partial else {}),
        **({"rolling": rolling} if rolling is not None else {}))
    with session_lifecycle.artifact_producer(session_id):
        _minutes_revalidate_exact(session, directory_identity, authority)
        try:
            minutes_mod.publish_minutes_computation(
                str(session), computation, authority=authority,
                source_revalidator=lambda: _minutes_revalidate_exact(session, directory_identity, authority),
                **({"replace_paths": replace_paths} if replace_paths else {}))
        except OSError as exc:
            if replace_paths and minutes_mod._read_minutes_status(str(session)) is None:
                # Recovery retired the extraction. Keep only the draft names
                # for retry, never a stale completion or extraction authority.
                minutes_mod._write_status(str(session), {
                    "status": "refresh_pending", "partial": True,
                    "docx_path": replace_paths[0],
                    "bilingual_docx_path": replace_paths[1],
                })
            raise MinutesRetryable(f"minutes publication infrastructure failed: {exc}") from exc
        if rolling is not None:
            try:
                rolling.save_if_changed()
            except OSError:
                pass  # only a later refresh run repeats the tail


def _chunk_lines(lines: list, size: int = 6000) -> list:
    """Group transcript Line dicts into <=size-char chunks (measured by
    their open_items.format_window() rendering), never splitting a single
    line's own render across chunks. Mirrors summarize.py's own _chunks()
    greedy-accumulation approach (F3 spec §2.4's chunking note), adapted for
    structured Line dicts instead of a raw text blob. `n` values are
    pre-assigned globally before chunking and never renumbered here, so a
    citation naming a line in one chunk stays valid regardless of which
    chunk produced it."""
    import open_items

    chunks: list = []
    current: list = []
    current_len = 0
    for line in lines:
        rendered_len = len(open_items.format_window([line]))
        if current and current_len + rendered_len > size:
            chunks.append(current)
            current, current_len = [], 0
        current.append(line)
        current_len += rendered_len
    if current:
        chunks.append(current)
    return chunks


def _closing_assignment_events(lines, utterances, session_id, state):
    """Propose a missing final spoken commitment, even after older recoveries."""
    import math
    from translate_validators import production_blocking_failures, weekday_names
    import open_items
    import rolling_open_items

    if not lines or lines != rolling_open_items.manifest_lines(utterances):
        return []
    rows = [row for row in utterances if row["asr_text"].strip()]
    if len({row["id"] for row in rows}) != len(rows):
        return []
    for row in rows:
        start, end = row.get("audio_start"), row.get("audio_end")
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or not 0 <= start < end or not math.isfinite(end)):
            return []
    last = max(range(len(rows)), key=lambda i: rows[i]["audio_end"])
    if any(i != last and row["audio_end"] > rows[last]["audio_start"]
           or i > last and row.get("recovered") is not True for i, row in enumerate(rows)):
        return []
    from rolling_summary import nonbinding_brief_context
    if nonbinding_brief_context(value for i, row in enumerate(rows) if i != last
                               for value in (row.get("asr_text"), row.get("mt_text"))):
        return []
    line = lines[last]
    task = line["text"].strip()
    owner = open_items.assignment_owner_hint(line, task, task, None)
    translation = line.get("translation") or ""
    if (not owner or open_items.config.scrub_counterparty_name(task) != task
            or weekday_names(translation, "ko") != weekday_names(task, "en")
            or production_blocking_failures(task, translation, "en-ko")
            or any(line["utt_id"] in d.source_utt_ids for d in state.values())
            or open_items.is_duplicate(task, [d.text for d in state.values()])):
        return []
    due = task.rstrip(".").split()[-1]
    key = hashlib.sha256(json.dumps([session_id, line["utt_id"], task], ensure_ascii=False).encode()).hexdigest()
    batch = open_items.candidate_events(dict(kind="action", item=task, what_needs_to_happen=task,
        owner_stated=owner, due_stated=due, uids=[line["uid"]], utt_ids=[line["utt_id"]]), session_id)
    for event in batch:
        event["decision_id"] = key
        event["actor"] = "reconciler"
    return batch


def _source_result_request_events(
    lines: list[dict], session_id: str, state: dict, *, source_rows=None,
) -> list[dict]:
    """Project explicit unassigned requests from the complete source snapshot."""
    import math
    import open_items
    from decision_ledger import new_event
    from rolling_summary import CANCEL_REQUEST, nonbinding_brief_context
    from terminology import TerminologyEngine
    from translate_validators import is_untranslated_final, production_blocking_failures, result_request_terms

    if nonbinding_brief_context(value for row in lines
                                for value in (row.get("text"), row.get("translation"))):
        return []

    sources = {}
    for row in source_rows or ():
        key = (row.get("id"), row.get("lang"), row.get("asr_text"), row.get("mt_text") or "")
        sources.setdefault(key, []).append(row)
    bounds = {}
    for line in lines:
        matches = sources.get((line.get("utt_id"), line.get("lang"), line.get("text"),
                               line.get("translation") or ""), [])
        if len(matches) != 1:
            continue
        start, end = matches[0].get("audio_start"), matches[0].get("audio_end")
        if (type(start) in (int, float) and type(end) in (int, float)
                and math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            bounds[id(line)] = (start, end)

    engine = None
    events = []
    texts = [decision.text for decision in state.values()]
    for line in lines:
        source = str(line.get("text") or "").strip()
        if (line.get("lang") != "ko" or line.get("unclear")
                or "결과" not in source or "주세요" not in source):
            continue
        if engine is None:
            engine = TerminologyEngine()
        terms = result_request_terms(source, engine.protect_request(source))
        if terms is None:
            continue
        verb, equipment, test = terms
        task = f"{verb.capitalize()} the {test} results for the {equipment}."
        if production_blocking_failures(source, task, "ko-en"):
            continue
        retired = False
        ambiguous = False
        past = {"share": "shared", "provide": "provided", "review": "reviewed", "confirm": "confirmed"}[verb]
        nouns = set(open_items._content_tokens(equipment, test, "results"))
        request_bounds = bounds.get(id(line))
        for later in lines:
            if later is line:
                continue
            later_bounds = bounds.get(id(later))
            if request_bounds and later_bounds and later_bounds[1] <= request_bounds[0]:
                continue
            text = str(later.get("text") if later.get("lang") == "en"
                       else later.get("translation") or "").strip()
            withdrawal = str(later.get("text") or "") + " " + str(later.get("translation") or "")
            unclear_withdrawal = later.get("unclear") and re.search(
                r"취소|철회|필요\s*없|(?:공유|제공|검토|확인)하지|"
                r"\b(?:cancel|withdraw|retract|never mind|no need)\b", withdrawal, re.I)
            untranslated_withdrawal = (later.get("lang") == "ko"
                and is_untranslated_final(str(later.get("text") or ""), text, "ko-en")
                and re.search(r"취소|철회|필요\s*없|(?:공유|제공|검토|확인)하지", str(later.get("text") or "")))
            vague = re.fullmatch(r"(?:please\s+)?(?:cancel|withdraw|drop|forget|ignore)\s+"
                                r"(?:that|this|it|the request|the instruction)[.!]?|(?:never mind|no need)[.!]?", text, re.I)
            if unclear_withdrawal or untranslated_withdrawal or vague:
                ambiguous = True
                continue
            if later.get("unclear") or re.match(r"(?:if|unless)\b", text, re.I):
                continue
            related = nouns <= set(open_items._content_tokens(text))
            completion = (past in open_items._content_tokens(text) and related and not re.search(
                r"\b(?:will|would|might|not|never|pending|tomorrow|if|unless)\b|n['’]t\b|['’]ll\b", text, re.I))
            withdrawn = related and re.search(rf"\b(?:not|never|don't)\s+{verb}\b", text, re.I)
            generic = bool(CANCEL_REQUEST.match(re.sub(r"^please\s+", "", text, flags=re.I)))
            if not (generic or open_items._supports_resolution(task, later) or completion or withdrawn):
                continue
            if (not request_bounds or not later_bounds or later_bounds[0] < request_bounds[1]):
                ambiguous = True
                continue
            if generic and any(
                not bounds.get(id(other)) or (
                    bounds[id(other)][1] > request_bounds[1]
                    and bounds[id(other)][0] < later_bounds[0])
                for other in lines if other is not line and other is not later
            ):
                ambiguous = True
                continue
            retired = True
            break
        task = open_items.config.scrub_counterparty_name(task)
        quoted = open_items.config.scrub_counterparty_name(str(line.get("translation") or ""))
        key = hashlib.sha256(json.dumps({"session_id": session_id, "request": task,
                            "utt_id": line["utt_id"]}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        matches = [decision for decision in state.values()
                   if set(decision.source_utt_ids) == {line["utt_id"]}
                   and decision.text.strip().rstrip(".!?").casefold()
                   in {task.rstrip(".!?").casefold(), quoted.strip().rstrip(".!?").casefold()}]
        if retired:
            events.extend(new_event("axis_transitioned", decision_id=decision.decision_id,
                                    axis="review", to_state="rejected", actor="reconciler",
                                    reason="resolved_or_cancelled")
                          for decision in matches if decision.decision_id == key and decision.review == "candidate")
            continue
        if ambiguous or matches or open_items.is_duplicate(task, texts):
            continue
        if key in state:
            continue
        batch = open_items.candidate_events(dict(kind="action", item=task, what_needs_to_happen=task,
                    owner_stated=None, due_stated=None, uids=[line["uid"]], utt_ids=[line["utt_id"]]), session_id)
        for event in batch:
            event["decision_id"] = key
            event["actor"] = "reconciler"
        events.extend(batch)
        texts.append(task)
    return events


def _extract_full_transcript(
    client, lines: list, known_items: list, *, strict: bool = False,
    cancel_cb=None, max_output_tokens: int | None = None,
):
    """One full extraction pass over the whole transcript, chunked per
    §2.4's chunking note so a long meeting doesn't blow the model's context.
    Returns (accepted_items, drops)."""
    import open_items

    accepted_all = []
    drops_total = {"low_confidence": 0, "citation_failed": 0}
    known = list(known_items)
    for chunk in _chunk_lines(lines):
        raw = open_items.call_extract(
            client,
            chunk,
            known,
            strict=strict,
            cancel_cb=cancel_cb,
            max_output_tokens=max_output_tokens,
        )
        accepted, drops = open_items.validate_candidates(raw, chunk)
        for key, count in drops.items():
            drops_total[key] = drops_total.get(key, 0) + count
        accepted_all.extend(accepted)
        # Feed this chunk's own finds forward so a later chunk's prompt
        # doesn't re-propose the same item as "genuinely new".
        known = known + [item["item"] for item in accepted]
    # An instruction and its correction may straddle the model's input limit.
    return open_items.apply_tracker_revisions(accepted_all, lines), drops_total


def _extract_consistency_runs(client, lines: list, known_items: list, k: int, **kwargs):
    """Up to `k` full extraction passes plus their summed drop counts.

    `open_items.match_across_runs` anchors on the FIRST pass and keeps an item
    only if every other pass confirms it, so when the first pass accepted
    nothing no later pass can change the outcome. Stop there instead of paying
    for k-1 more full-transcript passes (each is one model call per chunk).
    Returns (runs, drops)."""
    runs: list = []
    drops_total: dict = {}
    for _ in range(k):
        accepted, drops = _extract_full_transcript(client, lines, known_items, **kwargs)
        for key, count in drops.items():
            drops_total[key] = drops_total.get(key, 0) + count
        runs.append(accepted)
        if not accepted:
            break
    return runs, drops_total


def _reconcile_consistency_runs(client, lines: list, candidates: list, k: int, **kwargs) -> list:
    """Up to `k` reconciliation attempts.

    `open_items.merge_reconcile_verdicts` downgrades a candidate only if EVERY
    attempt returned the same downgrade, so an attempt with no downgrade at all
    already decides the whole outcome (every candidate stays open). Stop there:
    each further attempt re-sends the full transcript, the largest prompts of
    the whole open-items job."""
    import open_items

    runs: list = []
    for _ in range(k):
        verdicts = _reconcile_one_attempt(client, lines, candidates, **kwargs)
        runs.append(verdicts)
        if not any(v.get("verdict") in open_items._DOWNGRADE_VERDICTS for v in verdicts):
            break
    return runs


def _merge_chunk_verdicts(chunk_verdict_lists: list) -> list:
    """Combine one reconciliation attempt's per-chunk verdict lists into ONE
    verdict list (one entry per candidate_n that appeared in any chunk),
    preferring any non-still_open verdict a chunk found over a chunk that
    saw no relevant content and defaulted to still_open. This is what makes
    chunking change token cost, not correctness: a chunk with nothing
    relevant to a candidate contributes nothing, and the chunk that actually
    contains the candidate's later context supplies the real verdict."""
    by_candidate = {}
    for verdicts in chunk_verdict_lists:
        for verdict in verdicts:
            n = verdict.get("candidate_n")
            if n is None:
                continue
            existing = by_candidate.get(n)
            if existing is None or (
                existing.get("verdict") == "still_open"
                and verdict.get("verdict") != "still_open"
            ):
                by_candidate[n] = verdict
    return list(by_candidate.values())


def _reconcile_one_attempt(
    client, lines: list, candidates: list, *, strict: bool = False,
    cancel_cb=None, max_output_tokens: int | None = None,
) -> list:
    """One complete verdict opinion over ALL candidates, chunked per §2.4's
    note when the transcript exceeds ~12000 rendered characters. Simpler
    than the spec's per-candidate +-20-line windowing (every chunk call
    carries every candidate rather than only the ones whose citations fall
    in it) -- correctness-preserving via _merge_chunk_verdicts above, at the
    cost of extra tokens for a meeting long enough to need this at all."""
    import open_items

    rendered = open_items.format_window(lines)
    if len(rendered) <= 12000:
        return open_items.call_reconcile(
            client,
            lines,
            candidates,
            strict=strict,
            cancel_cb=cancel_cb,
            max_output_tokens=max_output_tokens,
        )
    chunk_results = [
        open_items.call_reconcile(
            client,
            chunk,
            candidates,
            strict=strict,
            timeline=lines,
            cancel_cb=cancel_cb,
            max_output_tokens=max_output_tokens,
        )
        for chunk in _chunk_lines(lines, size=12000)
    ]
    return _merge_chunk_verdicts(chunk_results)


def _export_open_items_tracker(session: Path) -> dict:
    """Produce this meeting's open-items workbook. Never raises.

    2026-08-06. This is the step that was missing. `open_items.export_xlsx`
    had exactly one production caller -- the `open_items_export` WS command --
    and the only sender of that command was the live review panel commit
    06511a2 unmounted. So the tracker, the owner's own specified deliverable,
    silently stopped being produced by anything while the wrap-up overlay went
    on advertising it. It belongs here, on the end-of-meeting path, for the
    same reason the reconciliation itself does: a deliverable that depends on
    somebody pressing a button in a particular screen stops existing the day
    that screen changes, and does not say so.

    Gated on `config.artifact_enabled("open_items")`. Producing an artifact
    nobody asked for is not a free feature -- five people in one meeting each
    running Malbit produces five trackers for one meeting, and now the team
    has to work out which is the real one (config.py's artifact-choice block
    states the owner's reasoning in full). The scheduler already refuses to
    queue this job unless MALBIT_POST_OPEN_ITEMS is on, so in the normal path
    this check agrees with the one that got us here; it earns its place on the
    paths that bypass the scheduler -- a manual `post_job_runner.py open_items
    DIR` run, and a `post_job_retry` for a session sealed under a choice the
    user has since changed. The flag is read through `artifact_enabled` rather
    than by hand so this gate and the vocabulary that describes it cannot
    disagree.

    Failures are RETURNED, not raised, so `write_metrics` still records what
    the reconciliation found before the caller escalates. The caller then
    fails the post-job loudly -- silence is the defect this whole change
    exists to remove, and "Open items ready" over a file that was never
    written is exactly the shape it took.
    """
    import config
    import open_items

    if not config.artifact_enabled("open_items"):
        return {"status": "disabled", "reason": "artifact_choice"}
    try:
        # replace=True: this job can run more than once for one meeting (the
        # arbiter preempts the subprocess without recording completion;
        # post_job_retry re-runs a job that failed after the export had
        # already landed). One meeting must end with one tracker, not a
        # numbered pile of them.
        return open_items.produce_tracker(str(session), replace=True)
    except Exception as exc:
        # The full traceback, not just the message: an OSError raised deep
        # inside openpyxl says almost nothing on its own, and post-jobs.log is
        # the only record anyone gets of a subprocess that already exited.
        traceback.print_exc()
        print(f"[open-items] tracker export failed: {exc}", flush=True)
        return {"status": "failed", "detail": str(exc)}


def _archive_open_item_lines(
    session: Path,
    archive_rows: list[dict],
    *,
    manifest_text: str | None = None,
) -> list[dict]:
    """Build repaired open-item inputs by stable ``utt_id``, never position.

    ``transcript_archive.txt`` is intentionally human-readable and therefore
    has no embedded join key.  Pairing its parsed rows with
    ``archive_manifest.json`` by list index silently moved citations whenever
    one malformed/blank transcript row was skipped.  The archive manifest
    already owns the repaired text and original ``utt_id``; the immutable live
    utterance manifest supplies the speaker for that same explicit key.
    """
    live_manifest = session / "utterances.jsonl"
    if manifest_text is None:
        if not live_manifest.is_file():
            raise RuntimeError(
                "utterances.jsonl missing — archive citations cannot be resolved"
            )
        try:
            manifest_text = live_manifest.read_text(encoding="utf-8")
        except OSError as exc:
            raise RuntimeError("utterances.jsonl is unavailable") from exc
    speakers_by_id: dict[str, str] = {}
    for line_number, row_text in enumerate(manifest_text.splitlines(), 1):
        if not row_text.strip():
            continue
        try:
            row = json.loads(row_text)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"utterances.jsonl row {line_number} is invalid"
            ) from exc
        utt_id = row.get("id")
        if not isinstance(utt_id, str) or not utt_id:
            continue
        speaker = str(row.get("speaker") or "")
        prior = speakers_by_id.get(utt_id)
        if prior is not None and prior != speaker:
            raise RuntimeError(
                f"utterance {utt_id} has conflicting speaker identity"
            )
        speakers_by_id[utt_id] = speaker

    result = []
    seen_ids: set[str] = set()
    for index, row in enumerate(archive_rows, 1):
        if not isinstance(row, dict):
            raise RuntimeError(f"archive manifest row {index} is invalid")
        utt_id = row.get("utt_id")
        if not isinstance(utt_id, str) or not utt_id:
            raise RuntimeError(f"archive manifest row {index} lacks a stable utt_id")
        if utt_id in seen_ids:
            raise RuntimeError(f"archive manifest repeats utterance {utt_id}")
        seen_ids.add(utt_id)
        if utt_id not in speakers_by_id:
            raise RuntimeError(
                f"archive utterance {utt_id} is absent from utterances.jsonl"
            )
        text = row.get("text")
        translation = row.get("translation")
        language = row.get("decoded_lang") or row.get("prior_lang") or ""
        if not isinstance(text, str) or not isinstance(translation, str):
            raise RuntimeError(f"archive utterance {utt_id} has invalid repaired text")
        if not text.strip():
            continue
        result.append(
            {
                "n": len(result) + 1,
                "uid": utt_id.removeprefix("utt_"),
                "utt_id": utt_id,
                "speaker": speakers_by_id[utt_id],
                "lang": str(language),
                "text": text,
                "translation": translation,
            }
        )
    return result


def _run_open_items_legacy(session: Path, *, require_deferred: bool = False) -> None:
    """F3 end-of-meeting reconciliation (§6.3). Reads utterances.jsonl +
    decisions.jsonl; appends ledger events, then writes the meeting's
    open-items tracker (.xlsx) into its meeting folder -- see
    `_export_open_items_tracker`. Never touches audio or transcript files
    (audio/transcript-separation rule); never blocks the Stop path (this runs
    later, as its own post-job subprocess, and the tracker is written at the
    END of it, so adding the workbook moved nothing onto Stop)."""
    import open_items
    from decision_ledger import (
        DecisionLedgerStore,
        LedgerConcurrentWrite,
        RECONCILIATION_BATCH_KIND,
        expand_reconciliation_batches,
        new_event,
        reconciliation_batch_id,
        reduce_events,
    )

    import summarize

    session = session.resolve()
    session_id = session.name

    def read_regular(
        directory_descriptor: int, name: str, *, required: bool = True
    ) -> bytes | None:
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(name, flags, dir_fd=directory_descriptor)
        except FileNotFoundError:
            if not required:
                return None
            raise RuntimeError(f"{name} missing — nothing to reconcile") from None
        except OSError as exc:
            raise RuntimeError(f"open-items source {name} is unavailable") from exc
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                raise RuntimeError(f"open-items source {name} is not a regular file")
            limit = OPEN_ITEMS_SOURCE_LIMITS.get(name)
            if limit is None:
                raise RuntimeError(f"open-items source {name} has no size policy")
            if before.st_size > limit:
                raise RuntimeError(f"open-items source {name} is oversized")
            chunks = []
            bytes_read = 0
            while chunk := os.read(descriptor, 1024 * 1024):
                bytes_read += len(chunk)
                if bytes_read > limit:
                    raise RuntimeError(f"open-items source {name} is oversized")
                chunks.append(chunk)
            after = os.fstat(descriptor)
            if (
                (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                or sum(map(len, chunks)) != after.st_size
            ):
                raise OpenItemsSourceChanged(
                    f"open-items source {name} changed while snapshotting"
                )
            return b"".join(chunks)
        finally:
            os.close(descriptor)

    def parse_ledger(raw: bytes) -> list[dict]:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RuntimeError("open-items decision ledger is unavailable") from exc
        events = []
        lines = text.splitlines(keepends=True)
        for index, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                event = json.loads(stripped)
            except json.JSONDecodeError as exc:
                if index == len(lines) - 1 and not line.endswith("\n"):
                    break
                raise RuntimeError(
                    f"open-items decision ledger row {index + 1} is corrupt"
                ) from exc
            if not isinstance(event, dict):
                raise RuntimeError(
                    f"open-items decision ledger row {index + 1} is invalid"
                )
            events.append(event)
        return events

    def source_snapshot() -> dict:
        directory_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        directory_flags |= getattr(os, "O_DIRECTORY", 0)
        directory_flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            directory_descriptor = os.open(session, directory_flags)
        except OSError as exc:
            raise RuntimeError("open-items session directory is unavailable") from exc
        try:
            state_raw = read_regular(directory_descriptor, "session.json")
            utterances_raw = read_regular(directory_descriptor, "utterances.jsonl")
            decisions_raw = (
                read_regular(directory_descriptor, "decisions.jsonl", required=False)
                or b""
            )
        finally:
            os.close(directory_descriptor)
        try:
            session_state = json.loads(state_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, AttributeError) as exc:
            raise RuntimeError("open-items session authority is unavailable") from exc
        if session_state.get("session_id") != session_id:
            raise RuntimeError("open-items session identity does not match its directory")
        post_job_status = (session_state.get("post_jobs") or {}).get("open_items")
        if require_deferred and post_job_status != "deferred":
            raise OpenItemsNotEligible(
                "open_items is not deferred for this scheduled run"
            )
        preferred = Path(summarize.preferred_transcript_path(str(session))).resolve()
        if preferred.parent != session or preferred.name not in {
            "transcript.txt",
            "transcript_archive.txt",
        }:
            raise RuntimeError("open-items transcript source escaped its session")
        try:
            directory_descriptor = os.open(session, directory_flags)
        except OSError as exc:
            raise RuntimeError("open-items session directory is unavailable") from exc
        try:
            transcript_raw = read_regular(directory_descriptor, preferred.name)
            archive_raw = (
                read_regular(directory_descriptor, "archive_manifest.json")
                if preferred.name == "transcript_archive.txt"
                else None
            )
        finally:
            os.close(directory_descriptor)

        if preferred.name == "transcript_archive.txt":
            try:
                archive_rows = json.loads(archive_raw.decode("utf-8"))
                archive_rows = archive_rows.get("utterances") or []
            except (UnicodeDecodeError, ValueError, json.JSONDecodeError, AttributeError):
                archive_rows = []
            try:
                manifest_text = utterances_raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise RuntimeError("open-items utterance source is unavailable") from exc
            lines = _archive_open_item_lines(
                session, archive_rows, manifest_text=manifest_text
            )
            if not lines:
                raise RuntimeError("archive transcript is empty — nothing to reconcile")
        else:
            lines = []
            try:
                manifest_text = utterances_raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise RuntimeError("open-items utterance source is unavailable") from exc
            for row_text in manifest_text.splitlines():
                if not row_text.strip():
                    continue
                try:
                    row = json.loads(row_text)
                except ValueError:
                    continue
                if not (row.get("asr_text") or "").strip():
                    continue
                uid = str(row.get("id") or "")
                lines.append(
                    {
                        "n": len(lines) + 1,
                        "uid": uid.removeprefix("utt_"),
                        "utt_id": uid,
                        "speaker": row.get("speaker") or "",
                        "lang": row.get("lang") or "",
                        "text": row["asr_text"],
                        "translation": row.get("mt_text") or "",
                    }
                )
        if not lines:
            raise RuntimeError("empty manifest — nothing to reconcile")

        digest = hashlib.sha256()
        for name, raw in (
            ("session.json", state_raw),
            (preferred.name, transcript_raw),
            ("utterances.jsonl", utterances_raw),
            ("archive_manifest.json", archive_raw or b""),
            ("decisions.jsonl", decisions_raw),
        ):
            digest.update(name.encode("utf-8") + b"\0" + raw + b"\0")
        content_digest = hashlib.sha256()
        for name, raw in (
            (preferred.name, transcript_raw),
            ("utterances.jsonl", utterances_raw),
            ("archive_manifest.json", archive_raw or b""),
        ):
            content_digest.update(name.encode("utf-8") + b"\0" + raw + b"\0")
        raw_events = parse_ledger(decisions_raw)
        events = expand_reconciliation_batches(raw_events)
        return {
            "digest": digest.hexdigest(),
            "content_digest": content_digest.hexdigest(),
            "lines": lines,
            "events": events,
            "raw_events": raw_events,
            "decisions_digest": hashlib.sha256(decisions_raw).hexdigest(),
            "state": reduce_events(events),
            "post_job_status": post_job_status,
        }

    with session_lifecycle.artifact_producer(session_id):
        snapshot = source_snapshot()
    lines = snapshot["lines"]
    state = snapshot["state"]
    k = OPEN_ITEMS_CONSISTENCY_RUNS
    import ollama_client

    client = ollama_client.client(open_items.OLLAMA_HOST)
    validation_drops = {"low_confidence": 0, "citation_failed": 0, "duplicate": 0}

    # (1) discovery: k full-transcript extraction runs, agreement-matched.
    runs, drops = _extract_consistency_runs(
        client, lines, [d.text for d in state.values()], k
    )
    for key, count in drops.items():
        validation_drops[key] = validation_drops.get(key, 0) + count
    existing_texts = [d.text for d in state.values()]
    planned_events = []
    for item in open_items.match_across_runs(runs):
        identity_payload = json.dumps(
            {
                "session_id": session_id,
                "source_digest": snapshot["content_digest"],
                "kind": item.get("kind"),
                "item": item.get("item"),
                "what_needs_to_happen": item.get("what_needs_to_happen"),
                "uids": item.get("uids"),
                "utt_ids": item.get("utt_ids"),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        deterministic_id = hashlib.sha256(identity_payload).hexdigest()
        duplicate = open_items.is_duplicate(item["item"], existing_texts)
        if duplicate:
            if deterministic_id not in state:
                validation_drops["duplicate"] += 1
            continue
        candidate_batch = open_items.candidate_events(item, session_id)
        generated_id = candidate_batch[0]["decision_id"]
        for event in candidate_batch:
            if event.get("decision_id") == generated_id:
                event["decision_id"] = deterministic_id
            event["actor"] = "reconciler"
            planned_events.append(event)
        if not duplicate:
            existing_texts.append(item["item"])
    state = reduce_events(snapshot["events"] + planned_events)

    # (2) verdicts on every still-open candidate, k-run agreement, downgrade-only.
    candidates = [d for d in state.values() if d.review == "candidate"]
    if candidates:
        vruns = _reconcile_consistency_runs(client, lines, candidates, k)
        merged = open_items.merge_reconcile_verdicts(vruns, len(candidates))
        for idx, decision in enumerate(candidates):
            verdict = merged.get(idx, "still_open")
            if verdict == "still_open":
                continue
            planned_events.append(
                new_event(
                    "axis_transitioned",
                    decision_id=decision.decision_id,
                    axis="review",
                    to_state="rejected",
                    actor="reconciler",
                    reason=verdict,
                )
            )

    with session_lifecycle.artifact_producer(session_id):
        current = source_snapshot()
        if require_deferred and current["post_job_status"] != "deferred":
            raise OpenItemsNotEligible(
                "open_items is no longer deferred for this session identity"
            )
        if current["digest"] != snapshot["digest"]:
            raise OpenItemsSourceChanged(
                "open-items inputs changed during inference"
            )
        store = DecisionLedgerStore(str(session))
        publish_events = []
        durable_state = store.state()
        for event in planned_events:
            if event.get("kind") == "axis_transitioned":
                decision = durable_state.get(event.get("decision_id"))
                if decision is None:
                    decision = reduce_events(
                        current["events"] + publish_events
                    ).get(event.get("decision_id"))
                if decision is None or decision.review != "candidate":
                    continue
            publish_events.append(event)
        if publish_events:
            batch_id = reconciliation_batch_id(publish_events)
            if not any(
                event.get("kind") == RECONCILIATION_BATCH_KIND
                and event.get("event_id") == batch_id
                for event in current["raw_events"]
            ):
                try:
                    store.append_if_digest(
                        {
                            "kind": RECONCILIATION_BATCH_KIND,
                            "event_id": batch_id,
                            "session_id": session_id,
                            "events": publish_events,
                        },
                        expected_sha256=current["decisions_digest"],
                    )
                except LedgerConcurrentWrite as exc:
                    raise OpenItemsSourceChanged(
                        "open-items decision ledger changed before publication"
                    ) from exc

        export = _export_open_items_tracker(session)
        open_items.write_metrics(
            str(session), store.state(), validation_drops, export=export
        )
    if export["status"] == "failed":
        raise RuntimeError(f"open-items tracker export failed: {export.get('detail')}")


def _open_items_declared_digest(value: str | None) -> tuple[str | None, bool]:
    """Return an actual verified model SHA-256 or explicit unknown authority.

    Hashing the word ``unknown`` makes a mutable model tag look content-pinned
    to machine consumers.  Development may remain explicitly unverified;
    production must provide the real model image digest and fails closed.
    """
    declaration = str(value or "").strip().lower()
    if (
        len(declaration) == 64
        and all(character in "0123456789abcdef" for character in declaration)
    ):
        return declaration, True
    if declaration not in {"", "missing", "unknown"}:
        raise OpenItemsNotEligible(
            "launcher LLM model digest must be an exact lowercase SHA-256")
    if os.environ.get("MALBIT_PRODUCTION") == "1":
        raise OpenItemsNotEligible(
            "production open-items generation requires a verified model digest")
    return None, False


def _open_items_external_plan(
    session: Path, *, title_override: str = "", materialize: bool = True,
    output_dir: str | None = None, route: str = "manual", partial: bool = False,
) -> tuple[str, str, str]:
    import config
    import external_artifacts
    import meeting_folder
    import open_items
    import open_items_transaction

    with session_lifecycle.artifact_producer(session.name):
        try:
            open_items_transaction._require_summary_admission(
                str(session), session.name, route=route)
        except open_items_transaction.OpenItemsPublicationCorrupt as exc:
            raise OpenItemsPublicationCorrupt(str(exc)) from exc
        except open_items_transaction.OpenItemsNotEligible as exc:
            raise OpenItemsNotEligible(str(exc)) from exc

    title = open_items.tracker_title(str(session), title_override)
    session_date = open_items.tracker_date(str(session))
    stem = config.document_stem(
        "open_items",
        date=session_date,
        fallback_stem=f"{session_date}-{title.replace(' ', '-')}",
    )
    # The exact session suffix prevents a distinct meeting on the same date
    # from sharing a mutable path.  This transaction never auto-replaces a
    # differing file at this path.
    # A draft gets its own, plainly named file: the final workbook then keeps
    # the canonical name, and the draft is removed once the final is published.
    filename = f"{stem}-{session.name[:8]}{'-DRAFT' if partial else ''}.xlsx"

    def authorize_folder(folder: str) -> None:
        external_artifacts.authorize(
            str(session), os.path.join(folder, filename), "open_items")

    if not materialize:
        # Bind the disabled artifact's never-published placeholder to its session.
        output_directory = str(session)
    elif output_dir is not None:
        output_directory = os.path.abspath(os.path.expanduser(output_dir))
        authorize_folder(output_directory)
        with session_lifecycle.artifact_producer(session.name):
            os.makedirs(output_directory, mode=0o700, exist_ok=True)
    else:
        with session_lifecycle.artifact_producer(session.name):
            output_directory = meeting_folder.resolve(
                str(session), before_materialize=authorize_folder)
    return title, session_date, os.path.join(output_directory, filename)


def _open_items_transaction_config(
    session: Path,
    *,
    external_path: str,
    route: str = "post_job",
    feature_flag: str,
    partial: bool = False,
) -> dict:
    import config
    import open_items
    import open_items_transaction

    declared_digest = get_startup_context().models.llm_digest
    model_digest, model_digest_verified = _open_items_declared_digest(
        declared_digest)
    model_identity = (
        open_items.OPEN_ITEMS_MODEL
        if model_digest_verified
        else f"{open_items.OPEN_ITEMS_MODEL} (digest unknown)"
    )
    languages = config.document_langs()
    translation_model = model_identity if languages != "en" else None
    translation_digest = model_digest if languages != "en" else None
    translation_digest_verified = (
        model_digest_verified if languages != "en" else None)
    return open_items_transaction.build_config(
        route=route,
        feature_flag=feature_flag,
        model=model_identity,
        model_digest=model_digest,
        model_digest_verified=model_digest_verified,
        translation_model=translation_model,
        translation_model_digest=translation_digest,
        translation_model_digest_verified=translation_digest_verified,
        extract_prompt_sha256=hashlib.sha256(
            open_items.EXTRACT_PROMPT.encode("utf-8")).hexdigest(),
        extract_schema_sha256=hashlib.sha256(
            open_items_transaction._canonical_json(
                open_items.EXTRACT_SCHEMA)).hexdigest(),
        reconcile_prompt_sha256=hashlib.sha256(
            open_items.RECONCILE_PROMPT.encode("utf-8")).hexdigest(),
        reconcile_schema_sha256=hashlib.sha256(
            open_items_transaction._canonical_json(
                open_items.RECONCILE_SCHEMA)).hexdigest(),
        consistency_runs=OPEN_ITEMS_CONSISTENCY_RUNS,
        max_output_tokens=open_items.DEFAULT_OUTPUT_TOKENS,
        runtime_limit_seconds=OPEN_ITEMS_RUNTIME_LIMIT_SECONDS,
        document_languages=languages,
        external_path=external_path,
        generator_build=get_startup_context().generator_build,
        partial=partial,
    )


def _rolling_state_writer(session_id: str):
    """How the post-Stop job saves rolling_open_items.json after reading a
    tail: under the session's producer lease, and never fatal -- the file is a
    shortcut for the next run, and the ledger events are the record."""
    import rolling_open_items

    def write(path, state):
        try:
            with session_lifecycle.artifact_producer(session_id):
                rolling_open_items._save(path, state)
        except (session_lifecycle.SessionPurged, session_lifecycle.SessionWorkBusy, OSError):
            pass
    return write


def _open_items_computation(
    session: Path,
    prepared: dict,
    *,
    title: str,
    session_date: str,
) -> dict:
    import tempfile

    import open_items
    import open_items_transaction
    from decision_ledger import (
        RECONCILIATION_BATCH_KIND,
        expand_reconciliation_batches,
        new_event,
        reconciliation_batch_id,
        reduce_events,
    )

    deadline = time.monotonic() + prepared["config"]["runtime_limit_seconds"]

    def deadline_reached() -> bool:
        return time.monotonic() >= deadline

    def ensure_deadline() -> None:
        if deadline_reached():
            raise OpenItemsRetryable(
                "open-items computation exceeded its prepared runtime bound")

    sources = open_items_transaction.read_prepared_sources(
        str(session), prepared)
    selected = prepared["selected_transcript"]
    try:
        utterance_rows = [
            json.loads(line.decode("utf-8"))
            for line in sources["utterances.jsonl"].splitlines()
        ]
        raw_events = [
            json.loads(line.decode("utf-8"))
            for line in sources["decisions.jsonl"].splitlines()
        ]
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise OpenItemsPublicationCorrupt(
            "prepared open-items JSONL changed semantics") from exc
    events = expand_reconciliation_batches(raw_events)
    state = reduce_events(events)

    import rolling_open_items
    if selected == "transcript_archive.txt":
        try:
            archive = json.loads(sources["archive_manifest.json"].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise OpenItemsPublicationCorrupt(
                "prepared archive manifest is malformed") from exc
        lines = _archive_open_item_lines(
            session,
            archive.get("utterances") or [],
            manifest_text=sources["utterances.jsonl"].decode("utf-8"),
        )
    else:
        lines = rolling_open_items.manifest_lines(utterance_rows)
    if not lines:
        raise OpenItemsNotEligible("empty manifest — nothing to reconcile")

    content_digest = hashlib.sha256()
    for name in (
        selected,
        "utterances.jsonl",
        *(("archive_manifest.json",) if selected == "transcript_archive.txt" else ()),
    ):
        content_digest.update(name.encode("utf-8") + b"\0" + sources[name] + b"\0")
    # Rolling open items: when rolling_open_items.json has already read these
    # lines, only the unread tail is read now and no whole-transcript pass (and
    # no whole-recording text) is involved. Missing, unreadable or foreign
    # state: None, and today's full-transcript path below runs unchanged.

    # A Stop tail still running in this sidecar finishes first (it saves the
    # state this job then finds covering the transcript).
    rolling_open_items.wait_stop_tail(
        session.name,
        rolling_open_items.STOP_ADMISSION_SECONDS + rolling_open_items.STOP_TAIL_SECONDS + 3.0)
    rolling = rolling_open_items.resume(
        str(session), session.name, lines, None,
        writer=_rolling_state_writer(session.name))
    # The whole-recording text, when the full_retranscribe job produced a valid
    # one, replaces the live lines (its bytes join the source digest). The job
    # finished before this one started (POST_JOB_DEPS); absent/unusable: the
    # live lines above stand.
    if rolling is None:
        import full_retranscribe

        try:
            full_raw = (session / full_retranscribe.FULL_TRANSCRIPT_NAME).read_bytes()
        except OSError:
            full_raw = None
        full_lines = (
            full_retranscribe.open_item_lines(
                session, full_raw, live_text=sources["utterances.jsonl"].decode("utf-8"))
            if full_raw is not None else None
        )
        if full_lines:
            lines = full_lines
            content_digest.update(
                full_retranscribe.FULL_TRANSCRIPT_NAME.encode("utf-8") + b"\0" + full_raw + b"\0")
        elif not raw_events and selected == "transcript.txt" and len(lines) <= 5:
            rolling = rolling_open_items.resume(
                str(session), session.name, lines, None, recover_brief=True,
                writer=_rolling_state_writer(session.name))
    validation_drops = {
        "low_confidence": 0,
        "citation_failed": 0,
        "duplicate": 0,
    }
    started_at = f"{time.time():.9f}"
    if rolling is not None:
        try:
            tail = rolling.finish(
                rolling_open_items.OllamaModel(
                    None, deadline, live=False,
                    extract_output_tokens=rolling_open_items.POST_JOB_EXTRACT_OUTPUT_TOKENS),
                deadline=deadline)
        except open_items.Cancelled as exc:
            raise OpenItemsRetryable(
                "open-items model exceeded its prepared runtime bound") from exc
        if not tail["complete"]:
            raise OpenItemsRetryable(
                "open-items model exceeded its prepared runtime bound")
        planned_events, duplicates = rolling_open_items.planned_events(
            rolling.state, session.name, state, lines=lines)
        for key, count in rolling.state["drops"].items():
            validation_drops[key] = validation_drops.get(key, 0) + count
        validation_drops["duplicate"] += duplicates
        extract_attempts = tail["extracts"]
        reconcile_attempts = tail["reconciles"]
    else:
        k = prepared["config"]["consistency_runs"]
        import ollama_client

        client = ollama_client.client(open_items.OLLAMA_HOST)
        try:
            runs, drops = _extract_consistency_runs(
                client,
                lines,
                [decision.text for decision in state.values()],
                k,
                strict=True,
                cancel_cb=deadline_reached,
                max_output_tokens=prepared["config"]["max_output_tokens"],
            )
        except open_items.Cancelled as exc:
            raise OpenItemsRetryable(
                "open-items model exceeded its prepared runtime bound") from exc
        for key, count in drops.items():
            validation_drops[key] = validation_drops.get(key, 0) + count

        existing_texts = [decision.text for decision in state.values()]
        planned_events: list[dict] = []
        for item in open_items.match_across_runs(runs):
            identity_payload = json.dumps({
                "session_id": session.name,
                "source_digest": content_digest.hexdigest(),
                "kind": item.get("kind"),
                "item": item.get("item"),
                "what_needs_to_happen": item.get("what_needs_to_happen"),
                "uids": item.get("uids"),
                "utt_ids": item.get("utt_ids"),
            }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            deterministic_id = hashlib.sha256(identity_payload).hexdigest()
            if open_items.is_duplicate(item["item"], existing_texts):
                if deterministic_id not in state:
                    validation_drops["duplicate"] += 1
                continue
            candidate_events = open_items.candidate_events(item, session.name)
            generated_id = candidate_events[0]["decision_id"]
            for event in candidate_events:
                if event.get("decision_id") == generated_id:
                    event["decision_id"] = deterministic_id
                event["actor"] = "reconciler"
                planned_events.append(event)
            existing_texts.append(item["item"])

        projected_state = reduce_events(events + planned_events)
        candidates = [
            decision for decision in projected_state.values()
            if decision.review == "candidate"
        ]
        extract_attempts = len(runs)
        reconcile_attempts = 0
        if candidates:
            try:
                verdict_runs = _reconcile_consistency_runs(
                    client,
                    lines,
                    candidates,
                    k,
                    strict=True,
                    cancel_cb=deadline_reached,
                    max_output_tokens=prepared["config"]["max_output_tokens"],
                )
            except open_items.Cancelled as exc:
                raise OpenItemsRetryable(
                    "open-items model exceeded its prepared runtime bound") from exc
            reconcile_attempts = len(verdict_runs)
            merged = open_items.merge_reconcile_verdicts(
                verdict_runs, len(candidates))
            for index, decision in enumerate(candidates):
                verdict = merged.get(index, "still_open")
                if verdict == "still_open":
                    continue
                planned_events.append(new_event(
                    "axis_transitioned",
                    decision_id=decision.decision_id,
                    axis="review",
                    to_state="rejected",
                    actor="reconciler",
                    reason=verdict,
                ))

    if prepared["config"].get("partial") is not True:
        projected_state = reduce_events(events + planned_events)
        if selected == "transcript.txt":
            planned_events.extend(_closing_assignment_events(lines, utterance_rows, session.name, projected_state))
        planned_events.extend(_source_result_request_events(
            lines, session.name, projected_state,
            source_rows=(utterance_rows if selected == "transcript.txt"
                         and lines == rolling_open_items.manifest_lines(utterance_rows) else None),
        ))
    final_state = reduce_events(events + planned_events)
    ledger_batch = None
    if planned_events:
        batch_id = reconciliation_batch_id(planned_events)
        ledger_batch = {
            "kind": RECONCILIATION_BATCH_KIND,
            "event_id": batch_id,
            "session_id": session.name,
            "events": planned_events,
        }
    rows = open_items.tracker_rows(list(final_state.values()))
    artifact_enabled = prepared["config"]["feature_flag"] == "1"
    result = (
        {
            "status": "complete",
            "path": prepared["config"]["external_path"],
            "rows": len(rows),
            "recorded": True,
        }
        if rows and artifact_enabled
        else (
            {"status": "skipped", "reason": "no_open_items", "rows": 0}
            if not rows
            else {"status": "disabled", "reason": "artifact_choice"}
        )
    )

    workbook_bytes = None
    ensure_deadline()
    with tempfile.TemporaryDirectory(prefix="malbit-open-items-compute-") as temporary:
        temporary_path = Path(temporary)
        os.chmod(temporary_path, 0o700)
        if rows and artifact_enabled:
            tracker = temporary_path / "open_items.xlsx"
            open_items.export_xlsx(
                rows,
                str(tracker),
                title=title,
                session_date=session_date,
                langs=prepared["config"]["document_languages"],
                draft=prepared["config"].get("partial") is True,
                session_state=json.loads(sources["session.json"].decode("utf-8")),
                source_captions=(utterance_rows if selected == "transcript.txt"
                                 and lines == rolling_open_items.manifest_lines(utterance_rows) else ()),
            )
            ensure_deadline()
            workbook_bytes = tracker.read_bytes()
        decisions = sources["decisions.jsonl"]
        if ledger_batch is not None:
            decisions += (
                json.dumps(
                    ledger_batch, ensure_ascii=False, sort_keys=True) + "\n"
            ).encode("utf-8")
        (temporary_path / "decisions.jsonl").write_bytes(decisions)
        metrics = open_items.write_metrics(
            str(temporary_path), final_state, validation_drops, export=result)
    ensure_deadline()

    return {
        "ledger_batch": ledger_batch,
        "workbook_bytes": workbook_bytes,
        "metrics": metrics,
        "outcome": (
            "skipped_disabled"
            if not artifact_enabled
            else ("complete" if rows else "skipped_no_items")
        ),
        "model_receipt": {
            "model": prepared["config"]["model"],
            "model_digest": prepared["config"]["model_digest"],
            "model_digest_verified": prepared["config"]["model_digest_verified"],
            "extract_attempts": extract_attempts,
            "reconcile_attempts": reconcile_attempts,
            "started_at": started_at,
            "completed_at": f"{time.time():.9f}",
        },
    }


def _open_items_manual_computation(
    session: Path,
    prepared: dict,
    *,
    title: str,
    session_date: str,
) -> dict:
    """Render one explicit ledger export from immutable prepared bytes."""
    import tempfile

    import open_items
    import open_items_transaction
    from decision_ledger import expand_reconciliation_batches, reduce_events

    deadline = time.monotonic() + prepared["config"]["runtime_limit_seconds"]

    def ensure_deadline() -> None:
        if time.monotonic() >= deadline:
            raise OpenItemsRetryable(
                "manual open-items export exceeded its prepared runtime bound")

    sources = open_items_transaction.read_prepared_sources(
        str(session), prepared)
    try:
        raw_events = [
            json.loads(line.decode("utf-8"))
            for line in sources["decisions.jsonl"].splitlines()
        ]
        events = expand_reconciliation_batches(raw_events)
        state = reduce_events(events)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise OpenItemsPublicationCorrupt(
            "prepared open-items ledger is malformed") from exc
    rows = open_items.tracker_rows(list(state.values()))
    export = (
        {
            "status": "complete",
            "path": prepared["config"]["external_path"],
            "rows": len(rows),
            "recorded": True,
        }
        if rows
        else {"status": "skipped", "reason": "no_open_items", "rows": 0}
    )
    started_at = f"{time.time():.9f}"
    workbook_bytes = None
    ensure_deadline()
    with tempfile.TemporaryDirectory(
        prefix="malbit-open-items-manual-compute-"
    ) as temporary:
        temporary_path = Path(temporary)
        os.chmod(temporary_path, 0o700)
        if rows:
            tracker = temporary_path / "open_items.xlsx"
            open_items.export_xlsx(
                rows,
                str(tracker),
                title=title,
                session_date=session_date,
                langs=prepared["config"]["document_languages"],
                session_state=json.loads(sources["session.json"].decode("utf-8")),
            )
            ensure_deadline()
            workbook_bytes = tracker.read_bytes()
        (temporary_path / "decisions.jsonl").write_bytes(
            sources["decisions.jsonl"])
        metrics = open_items.write_metrics(
            str(temporary_path), state, {}, export=export)
    ensure_deadline()
    return {
        "ledger_batch": None,
        "workbook_bytes": workbook_bytes,
        "metrics": metrics,
        "outcome": "complete" if rows else "skipped_no_items",
        "model_receipt": {
            "model": prepared["config"]["model"],
            "model_digest": prepared["config"]["model_digest"],
            "model_digest_verified": prepared["config"]["model_digest_verified"],
            "extract_attempts": 0,
            "reconcile_attempts": 0,
            "started_at": started_at,
            "completed_at": f"{time.time():.9f}",
        },
    }


def run_open_items_manual_export(
    session: Path, *, title: str = "",
) -> dict:
    """Run the explicit WebSocket export on the same durable transaction."""
    import open_items_transaction

    lexical_session = Path(os.path.abspath(session))
    title, session_date, external_path = _open_items_external_plan(
        lexical_session, title_override=title)
    transaction_config = _open_items_transaction_config(
        lexical_session,
        external_path=external_path,
        route="manual",
        feature_flag="1",
    )
    try:
        open_items_transaction.execute_transaction(
            str(lexical_session),
            transaction_config,
            lambda prepared: _open_items_manual_computation(
                lexical_session,
                prepared,
                title=title,
                session_date=session_date,
            ),
            selected_transcript="transcript.txt",
        )
        receipt, metrics = open_items_transaction.read_verified_persistent_result(
            str(lexical_session))
    except open_items_transaction.HumanEditedWorkbookConflict as exc:
        raise OpenItemsWorkbookConflict(str(exc)) from exc
    except open_items_transaction.OpenItemsSourceChanged as exc:
        raise OpenItemsSourceChanged(str(exc)) from exc
    except open_items_transaction.OpenItemsNotEligible as exc:
        raise OpenItemsNotEligible(str(exc)) from exc
    except open_items_transaction.OpenItemsRetryable as exc:
        raise OpenItemsRetryable(str(exc)) from exc
    except open_items_transaction.OpenItemsPublicationCorrupt as exc:
        raise OpenItemsPublicationCorrupt(str(exc)) from exc
    export = metrics.get("export")
    if not isinstance(export, dict):
        raise OpenItemsPublicationCorrupt(
            "open-items export metrics lack a verified outcome")
    if receipt["outcome"] == "skipped_no_items":
        return {"status": "skipped", "reason": "no_open_items", "rows": 0}
    rows = export.get("rows")
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        raise OpenItemsPublicationCorrupt(
            "open-items export metrics have an invalid row count")
    return {
        "status": "complete",
        "path": receipt["external_path"],
        "rows": rows,
        "recorded": True,
    }


def _open_items_generation_is_partial(session: Path) -> bool:
    """Whether an unfinished open-items generation was started as a draft."""
    import open_items_transaction

    try:
        generation = open_items_transaction.load_generation(str(session))
    except open_items_transaction.OpenItemsTransactionError:
        return False
    if generation is None or generation["phase"] == "committed":
        return False
    prepared = generation if generation["phase"] == "prepared" else generation["prepared"]
    return prepared["config"].get("partial") is True


def _supersede_partial_open_items(session: Path) -> tuple[str, dict] | None:
    """Clear a committed draft's session copies so the final can publish.

    Publication never replaces a differing workbook, so the draft's canonical
    session files (workbook, metrics, receipt) are removed first -- but only
    when the receipt still proves they are exactly what the draft transaction
    wrote. The draft's external file is NOT touched here: it stays readable
    until the final is published, and `_remove_superseded_draft` then removes
    it, and only if it is still the exact producer-owned file (a copy a person
    edited is left alone). Returns (external path, ownership) for that step.
    """
    import external_artifacts
    import open_items_transaction as transaction

    if not os.path.lexists(session / transaction.RECEIPT_NAME):
        return None
    with transaction.transaction_operation(str(session)):
        with session_lifecycle.artifact_producer(session.name):
            # A committed draft generation whose private cleanup never ran
            # would make the final look like a configuration change; set it
            # aside (it holds nothing the receipt below does not).
            try:
                leftover = transaction.load_generation(str(session))
            except transaction.OpenItemsTransactionError:
                leftover = None
            if leftover is not None and leftover["phase"] == "committed" and (
                leftover["prepared"]["config"].get("partial") is True
            ):
                transaction.quarantine_generation(str(session))
            try:
                receipt = transaction.verify_persistent_receipt(str(session))
            except transaction.OpenItemsTransactionError:
                return None
            if receipt["config"].get("partial") is not True:
                return None
            draft = None
            external = receipt.get("external_path")
            if external:
                with contextlib.suppress(Exception):
                    for row in external_artifacts.read_entries_strict(str(session)):
                        if row.get("path") == os.path.abspath(external) and isinstance(
                            row.get("ownership"), dict
                        ):
                            draft = (os.path.abspath(external), row["ownership"])
            # Receipt last: until it is gone the draft is still verifiable.
            for name in (
                transaction.TRACKER_NAME, transaction.METRICS_NAME,
                transaction.RECEIPT_NAME,
            ):
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(session / name)
            descriptor = os.open(session, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            return draft


def _remove_superseded_draft(session: Path, path: str, ownership: dict) -> None:
    import external_artifacts

    with session_lifecycle.artifact_producer(session.name):
        if external_artifacts.verify_owned_path(path, ownership):
            with contextlib.suppress(OSError):
                os.unlink(path)


def run_open_items(
    session: Path, *, require_deferred: bool = False, export_tracker: bool = False
) -> None:
    """Run one crash-convergent scheduled or explicit open-items operation."""
    feature_value = "1" if require_deferred or export_tracker else "0"
    route = "post_job" if require_deferred else "manual"

    import open_items
    import open_items_transaction

    lexical_session = Path(os.path.abspath(session))
    superseded = None
    try:
        # Finalize still outstanding: build a draft from the lines on disk.
        # A generation that was already started as a draft stays one, so a
        # restart after finalize resolved still converges on the same draft.
        partial = route == "post_job" and (
            finalize_deferred(lexical_session)
            or _open_items_generation_is_partial(lexical_session)
        )
        if route == "post_job" and not partial:
            superseded = _supersede_partial_open_items(lexical_session)
        title, session_date, external_path = _open_items_external_plan(
            lexical_session, materialize=feature_value == "1", route=route,
            partial=partial)
        transaction_config = _open_items_transaction_config(
            lexical_session,
            external_path=external_path,
            route=route,
            feature_flag=feature_value,
            partial=partial,
        )
        archive_manifest = lexical_session / "archive_manifest.json"
        selected_transcript = (
            "transcript_archive.txt"
            if os.path.lexists(archive_manifest)
            else "transcript.txt"
        )
        open_items_transaction.execute_transaction(
            str(lexical_session),
            transaction_config,
            lambda prepared: _open_items_computation(
                lexical_session,
                prepared,
                title=title,
                session_date=session_date,
            ),
            selected_transcript=selected_transcript,
        )
        if superseded is not None:
            _remove_superseded_draft(lexical_session, *superseded)
        import stop_drafts
        stop_drafts.remove_open_items_draft(str(lexical_session))   # Stop's first version
    except open_items.ModelOutputInvalid as exc:
        with contextlib.suppress(Exception):
            open_items_transaction.quarantine_generation(str(lexical_session))
        raise OpenItemsPublicationCorrupt(str(exc)) from exc
    except open_items_transaction.HumanEditedWorkbookConflict as exc:
        raise OpenItemsWorkbookConflict(str(exc)) from exc
    except open_items_transaction.OpenItemsSourceChanged as exc:
        raise OpenItemsSourceChanged(str(exc)) from exc
    except open_items_transaction.OpenItemsNotEligible as exc:
        raise OpenItemsNotEligible(str(exc)) from exc
    except open_items_transaction.OpenItemsRetryable as exc:
        raise OpenItemsRetryable(str(exc)) from exc
    except open_items_transaction.OpenItemsPublicationCorrupt as exc:
        raise OpenItemsPublicationCorrupt(str(exc)) from exc


def _archive_open_regular_at(
    directory_descriptor: int, name: str, *, required: bool
) -> tuple[int, tuple[int, ...]] | None:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=directory_descriptor)
    except FileNotFoundError:
        if required:
            raise ArchiveSourceChanged(f"archive source {name} is missing") from None
        return None
    except OSError as exc:
        raise ArchiveSourceChanged(f"archive source {name} is unavailable") from exc
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_size > ARCHIVE_SOURCE_LIMITS[name]
        ):
            raise ArchiveSourceChanged(f"archive source {name} is unsafe")
        return descriptor, _diarization_file_identity(metadata)
    except BaseException:
        os.close(descriptor)
        raise


def _archive_copy_snapshot_member(
    source_descriptor: int,
    source_identity: tuple[int, ...],
    destination_descriptor: int,
    name: str,
) -> tuple[list[int], str]:
    """Copy/hash one already-admitted FD without retaining purge authority."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    output = os.open(name, flags, 0o600, dir_fd=destination_descriptor)
    digest = hashlib.sha256()
    total = 0
    try:
        os.lseek(source_descriptor, 0, os.SEEK_SET)
        while chunk := os.read(source_descriptor, 1024 * 1024):
            total += len(chunk)
            if total > ARCHIVE_SOURCE_LIMITS[name]:
                raise ArchiveSourceChanged(f"archive source {name} is oversized")
            digest.update(chunk)
            view = memoryview(chunk)
            while view:
                written = os.write(output, view)
                if written <= 0:
                    raise OSError("short archive snapshot write")
                view = view[written:]
        os.fsync(output)
        current_source = _diarization_file_identity(os.fstat(source_descriptor))
        if current_source != source_identity or total != source_identity[3]:
            raise ArchiveSourceChanged(
                f"archive source {name} changed while snapshotting"
            )
        output_identity = _diarization_file_identity(os.fstat(output))
        return list(output_identity), digest.hexdigest()
    finally:
        os.close(output)


def _archive_read_intent(directory_descriptor: int) -> dict:
    try:
        raw = _read_diarization_projection_at(
            directory_descriptor, ARCHIVE_TRANSACTION_INTENT
        )
        intent = json.loads(raw.decode("utf-8"))
    except (OSError, RuntimeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArchivePublicationCorrupt("archive publication intent is corrupt") from exc
    base_keys = {
        "version", "session_id", "directory_identity", "transaction_identity",
        "generation_sha256", "phase", "sources", "source_digests",
        "snapshot_identities", "originals", "term_learning",
    }
    if (
        not isinstance(intent, dict)
        or not base_keys.issubset(intent)
        or intent.get("version") != 1
        or intent.get("phase") not in {"prepared", "computed"}
        or not re.fullmatch(r"[0-9a-f]{64}", str(intent.get("generation_sha256") or ""))
        or not isinstance(intent.get("sources"), dict)
        or not isinstance(intent.get("source_digests"), dict)
        or not isinstance(intent.get("snapshot_identities"), dict)
        or not isinstance(intent.get("originals"), dict)
        or not isinstance(intent.get("term_learning"), bool)
    ):
        raise ArchivePublicationCorrupt("archive publication intent is invalid")
    expected_keys = (
        base_keys | {"outputs", "output_digests"}
        if intent["phase"] == "computed"
        else base_keys
    )
    if set(intent) != expected_keys:
        raise ArchivePublicationCorrupt("archive publication intent has unknown fields")
    sources = intent["sources"]
    source_names = set(sources)
    expected_outputs = {"transcript_archive.txt", "archive_manifest.json"}
    if intent["term_learning"]:
        expected_outputs.add("archive_term_candidates.json")

    def identity_is(value, length):
        return (
            isinstance(value, list)
            and len(value) == length
            and all(
                isinstance(item, int) and not isinstance(item, bool)
                for item in value
            )
        )
    if (
        not {"session.json", "utterances.jsonl", "transcript.txt"}.issubset(source_names)
        or not source_names.issubset(ARCHIVE_SOURCE_LIMITS)
        or not source_names.intersection(
            {"mic.pcm", "mic.wav", "system.pcm", "system.wav", "audio.wav"}
        )
        or set(intent["source_digests"]) != source_names
        or set(intent["snapshot_identities"]) != source_names
        or set(intent["originals"]) != expected_outputs
        or not identity_is(intent["directory_identity"], 3)
        or not identity_is(intent["transaction_identity"], 3)
        or any(not identity_is(value, 7) for value in sources.values())
        or any(
            not re.fullmatch(r"[0-9a-f]{64}", str(value or ""))
            for value in intent["source_digests"].values()
        )
        or any(
            not identity_is(value, 7)
            for value in intent["snapshot_identities"].values()
        )
        or any(
            value is not None and not identity_is(value, 6)
            for value in intent["originals"].values()
        )
    ):
        raise ArchivePublicationCorrupt("archive publication intent is invalid")
    binding = {
        key: intent[key]
        for key in (
            "version",
            "session_id",
            "directory_identity",
            "transaction_identity",
            "sources",
            "source_digests",
            "snapshot_identities",
            "term_learning",
        )
    }
    expected_generation = hashlib.sha256(
        json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if intent["generation_sha256"] != expected_generation:
        raise ArchivePublicationCorrupt("archive generation digest is invalid")
    if intent["phase"] == "computed":
        outputs = intent.get("outputs")
        output_digests = intent.get("output_digests")
        if (
            not isinstance(outputs, dict)
            or not isinstance(output_digests, dict)
            or set(outputs) != expected_outputs
            or set(output_digests) != expected_outputs
            or any(not identity_is(value, 6) for value in outputs.values())
            or any(
                not re.fullmatch(r"[0-9a-f]{64}", str(value or ""))
                for value in output_digests.values()
            )
        ):
            raise ArchivePublicationCorrupt("archive computed intent is incomplete")
    return intent


def _archive_validate_generation_authority(
    session_descriptor: int,
    session_id: str,
    session_identity: tuple[int, int, int],
    transaction_identity: tuple[int, int, int],
    intent: dict,
) -> None:
    """Constant-time owner/source binding before any staged model work."""
    if (
        intent.get("session_id") != session_id
        or tuple(intent.get("directory_identity") or ()) != session_identity
        or tuple(intent.get("transaction_identity") or ()) != transaction_identity
    ):
        raise ArchivePublicationCorrupt(
            "archive publication authority does not match its owner"
        )
    for name, expected in intent["sources"].items():
        if _file_identity_at(session_descriptor, name) != tuple(expected):
            raise ArchiveSourceChanged(f"archive source {name} changed")


def _archive_write_intent(
    directory_descriptor: int, intent: dict, *, replace: bool = False
) -> None:
    name = ARCHIVE_TRANSACTION_INTENT + (".next" if replace else "")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(name, flags, 0o600, dir_fd=directory_descriptor)
    try:
        raw = (json.dumps(intent, sort_keys=True, separators=(",", ":")) + "\n").encode()
        view = memoryview(raw)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("short archive intent write")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    if replace:
        os.replace(
            name,
            ARCHIVE_TRANSACTION_INTENT,
            src_dir_fd=directory_descriptor,
            dst_dir_fd=directory_descriptor,
        )
    _fsync_descriptor(directory_descriptor)


def _archive_validate_output(
    directory_descriptor: int, name: str
) -> tuple[list[int], str]:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=directory_descriptor)
    except OSError as exc:
        raise RuntimeError(
            f"archive regeneration produced no artifact: {name}"
        ) from exc
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
    total = 0
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_mode & 0o077
            or before.st_size > ARCHIVE_OUTPUT_LIMITS[name]
        ):
            raise RuntimeError(f"archive output {name} is unsafe")
        while chunk := os.read(descriptor, 1024 * 1024):
            total += len(chunk)
            if total > ARCHIVE_OUTPUT_LIMITS[name]:
                raise RuntimeError(f"archive output {name} is oversized")
            digest.update(chunk)
            decoder.decode(chunk)
        decoder.decode(b"", final=True)
        after = os.fstat(descriptor)
        stable_identity = _diarization_file_identity(after)
        if stable_identity != _diarization_file_identity(before) or total != after.st_size:
            raise RuntimeError(f"archive output {name} changed while hashing")
        publication_identity = (
            after.st_dev,
            after.st_ino,
            after.st_mode,
            after.st_size,
            after.st_mtime_ns,
            after.st_nlink,
        )
        return list(publication_identity), digest.hexdigest()
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"archive output {name} is not UTF-8") from exc
    finally:
        os.close(descriptor)


def _archive_remove_work_at(
    parent_descriptor: int,
    name: str,
    *,
    expected_identity: tuple[int, int, int] | None = None,
) -> bool:
    try:
        descriptor, identity = _open_private_directory_at(
            parent_descriptor, name, label="archive private work directory"
        )
    except DiarizationPublicationCorrupt:
        return False
    try:
        if expected_identity is not None and identity != expected_identity:
            return False
        allowed = set(ARCHIVE_SOURCE_LIMITS) | set(ARCHIVE_OUTPUT_LIMITS) | {
            ARCHIVE_TRANSACTION_INTENT,
            ARCHIVE_TRANSACTION_INTENT + ".next",
        }
        examined = 0
        names = []
        with os.scandir(descriptor) as entries:
            for entry in entries:
                examined += 1
                if examined > ARCHIVE_WORK_MEMBER_LIMIT or entry.name not in allowed:
                    return False
                try:
                    metadata = entry.stat(follow_symlinks=False)
                except OSError:
                    return False
                if not stat.S_ISREG(metadata.st_mode):
                    return False
                names.append(entry.name)
        for child in names:
            try:
                os.unlink(child, dir_fd=descriptor)
            except FileNotFoundError:
                pass
        _fsync_descriptor(descriptor)
    finally:
        os.close(descriptor)
    try:
        current = os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
        if _diarization_directory_identity(current) != identity:
            return False
        os.rmdir(name, dir_fd=parent_descriptor)
        _fsync_descriptor(parent_descriptor)
        return True
    except OSError:
        return False


def _archive_state_at(directory_descriptor: int, session_id: str) -> dict:
    raw = _read_diarization_source(directory_descriptor, "session.json")
    try:
        state = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("archive session authority is corrupt") from exc
    if state.get("session_id") != session_id:
        raise RuntimeError("archive session identity is inconsistent")
    if (state.get("post_jobs") or {}).get("archive") != "deferred":
        raise ArchiveNotEligible("archive is not deferred for this session identity")
    return state


def _archive_recover_private_work(
    session_descriptor: int,
    session_id: str,
    session_identity: tuple[int, int, int],
    *, root_directory=None,
) -> tuple[int, tuple[int, int, int], dict] | None:
    """Adopt an intent-bearing pre-install generation; delete only orphans."""
    names = []
    with os.scandir(session_descriptor) as entries:
        for examined, entry in enumerate(entries, start=1):
            if examined > DIARIZATION_ORPHAN_SCAN_LIMIT:
                break
            if _ARCHIVE_WORK_NAME.fullmatch(entry.name):
                names.append(entry.name)
    for name in names:
        try:
            descriptor, identity = _open_private_directory_at(
                session_descriptor, name, label="archive recovery work directory"
            )
        except DiarizationPublicationCorrupt:
            continue
        try:
            if _file_identity_at(descriptor, ARCHIVE_TRANSACTION_INTENT) is None:
                os.close(descriptor)
                descriptor = -1
                _archive_remove_work_at(session_descriptor, name, expected_identity=identity)
                continue
            intent = _archive_read_intent(descriptor)
            _archive_validate_generation_authority(
                session_descriptor,
                session_id,
                session_identity,
                identity,
                intent,
            )
            try:
                os.rename(name, ARCHIVE_TRANSACTION_DIR,
                    src_dir_fd=session_descriptor, dst_dir_fd=session_descriptor)
            except OSError:
                continue
            _fsync_descriptor(session_descriptor)
            retained = descriptor
            descriptor = -1
            return retained, identity, intent
        finally:
            pass
            if descriptor >= 0:
                os.close(descriptor)
    return None


def _archive_prepare_generation(
    session: Path, *, term_learning: bool = False
) -> tuple[int, tuple[int, int, int], dict]:
    """Install an immutable input generation; all bulk copy is lease-free."""
    session_id = session.name
    work_name = f".archive-work-{uuid.uuid4().hex}"
    source_descriptors: dict[str, tuple[int, tuple[int, ...]]] = {}
    work_descriptor = None
    work_identity = None
    session_identity = None
    try:
        with session_lifecycle.artifact_producer(session_id):
            session_descriptor, session_identity = _open_private_directory(
                session, label="archive session directory"
            )
            try:
                _archive_state_at(session_descriptor, session_id)
                try:
                    os.stat(
                        ARCHIVE_TRANSACTION_DIR,
                        dir_fd=session_descriptor,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    existing = None
                else:
                    try:
                        existing, existing_identity = _open_private_directory_at(
                            session_descriptor,
                            ARCHIVE_TRANSACTION_DIR,
                            label="archive publication directory",
                        )
                    except DiarizationPublicationCorrupt as exc:
                        raise ArchivePublicationCorrupt(
                            "archive publication directory is unsafe"
                        ) from exc
                if existing is not None:
                    try:
                        pass
                        existing_intent = _archive_read_intent(existing)
                        _archive_validate_generation_authority(
                            session_descriptor,
                            session_id,
                            session_identity,
                            existing_identity,
                            existing_intent,
                        )
                    except BaseException:
                        os.close(existing)
                        raise
                    return existing, existing_identity, existing_intent
                recovered = _archive_recover_private_work(
                    session_descriptor, session_id, session_identity, root_directory=session
                )
                if recovered is not None:
                    recovered_descriptor, recovered_identity, recovered_intent = recovered
                    return (
                        recovered_descriptor,
                        recovered_identity,
                        recovered_intent,
                    )
                for name in (
                    "session.json",
                    "utterances.jsonl",
                    "transcript.txt",
                    "diarization.txt",
                    "asr_drops.jsonl",
                    "capture_align_trace.jsonl",
                ):
                    required = name in {"session.json", "utterances.jsonl", "transcript.txt"}
                    opened = _archive_open_regular_at(
                        session_descriptor,
                        name,
                        required=required,
                    )
                    if opened is not None:
                        source_descriptors[name] = opened
                # Match archive_regen's own canonical resolver: one source per
                # channel, preferring crash-safe PCM over compacted WAV. Keep
                # mixed audio only when no channel-specific source exists.
                for channel in ("mic", "system"):
                    for name in (f"{channel}.pcm", f"{channel}.wav"):
                        opened = _archive_open_regular_at(
                            session_descriptor, name, required=False
                        )
                        if opened is not None:
                            source_descriptors[name] = opened
                            break
                if not any(
                    name in source_descriptors
                    for name in ("mic.pcm", "mic.wav", "system.pcm", "system.wav")
                ):
                    opened = _archive_open_regular_at(
                        session_descriptor, "audio.wav", required=False
                    )
                    if opened is not None:
                        source_descriptors["audio.wav"] = opened
                if not any(
                    name in source_descriptors
                    for name in ("mic.pcm", "mic.wav", "system.pcm", "system.wav", "audio.wav")
                ):
                    raise ArchiveSourceChanged("archive canonical audio is unavailable")
                os.mkdir(work_name, 0o700, dir_fd=session_descriptor)
                work_descriptor, work_identity = _open_private_directory_at(
                    session_descriptor, work_name, label="archive work directory"
                )
                _fsync_descriptor(session_descriptor)
            finally:
                os.close(session_descriptor)

        snapshot_identities = {}
        source_digests = {}
        for name, (descriptor, identity) in source_descriptors.items():
            if _diarization_file_identity(os.fstat(descriptor)) != identity:
                raise ArchiveSourceChanged(f"archive source {name} changed before copy")
            snapshot_identity, digest = _archive_copy_snapshot_member(
                descriptor, identity, work_descriptor, name)
            snapshot_identities[name] = snapshot_identity
            source_digests[name] = digest
        _fsync_descriptor(work_descriptor)

        binding = {
            "version": 1,
            "session_id": session_id,
            "directory_identity": list(session_identity),
            "transaction_identity": list(work_identity),
            "sources": {
                name: list(identity) for name, (_descriptor, identity) in source_descriptors.items()
            },
            "source_digests": source_digests,
            "snapshot_identities": snapshot_identities,
            "term_learning": term_learning,
        }
        generation_sha256 = hashlib.sha256(
            json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        intent = {
            **binding,
            "generation_sha256": generation_sha256,
            "phase": "prepared",
            "originals": {},
        }

        with session_lifecycle.artifact_producer(session_id):
            session_descriptor, current_session_identity = _open_private_directory(
                session, label="archive session directory"
            )
            try:
                _archive_state_at(session_descriptor, session_id)
                if current_session_identity != session_identity:
                    raise ArchiveSourceChanged("archive session directory changed")
                current_work = os.stat(
                    work_name, dir_fd=session_descriptor, follow_symlinks=False
                )
                if _diarization_directory_identity(current_work) != work_identity:
                    raise ArchiveSourceChanged("archive work directory changed")
                for name, expected in binding["sources"].items():
                    if _file_identity_at(session_descriptor, name) != tuple(expected):
                        raise ArchiveSourceChanged(f"archive source {name} changed")
                output_names = ["transcript_archive.txt", "archive_manifest.json"]
                if term_learning:
                    output_names.append("archive_term_candidates.json")
                intent["originals"] = {
                    name: (
                        list(value) if (value := _file_publication_identity_at(
                            session_descriptor, name
                        )) is not None else None
                    )
                    for name in output_names
                }
                _archive_write_intent(work_descriptor, intent)
                try:
                    os.rename(work_name, ARCHIVE_TRANSACTION_DIR,
                        src_dir_fd=session_descriptor, dst_dir_fd=session_descriptor)
                except OSError as rename_error:
                    try:
                        os.stat(
                            ARCHIVE_TRANSACTION_DIR,
                            dir_fd=session_descriptor,
                            follow_symlinks=False,
                        )
                    except FileNotFoundError:
                        raise rename_error
                    try:
                        winner, winner_identity = _open_private_directory_at(
                            session_descriptor,
                            ARCHIVE_TRANSACTION_DIR,
                            label="archive publication directory",
                        )
                    except DiarizationPublicationCorrupt as exc:
                        raise ArchivePublicationCorrupt(
                            "archive publication winner is unsafe"
                        ) from exc
                    try:
                        winner_intent = _archive_read_intent(winner)
                        _archive_validate_generation_authority(
                            session_descriptor,
                            session_id,
                            session_identity,
                            winner_identity,
                            winner_intent,
                        )
                    except BaseException:
                        os.close(winner)
                        raise
                    os.close(work_descriptor)
                    work_descriptor = None
                    _archive_remove_work_at(
                        session_descriptor, work_name, expected_identity=work_identity
                    )
                    work_descriptor = winner
                    work_identity = winner_identity
                    intent = winner_intent
                _fsync_descriptor(session_descriptor)
            finally:
                os.close(session_descriptor)
        return work_descriptor, work_identity, intent
    except OSError:
        if session_lifecycle.is_tombstoned(session_id):
            raise session_lifecycle.SessionPurged(
                "session artifact production is fenced"
            ) from None
        raise
    finally:
        pass
        for descriptor, _identity in source_descriptors.values():
            os.close(descriptor)
        if work_descriptor is not None and sys.exc_info()[0] is not None:
            os.close(work_descriptor)


def _write_stage_output_at(directory_descriptor, name, payload):
    """Owned-stage legacy writer; candidate lease replaces this callback."""
    limits = {**DIARIZATION_SOURCE_LIMITS, **DIARIZATION_PROJECTION_LIMITS, **ARCHIVE_OUTPUT_LIMITS}
    if name not in limits or type(payload) is not bytes or len(payload) > limits[name]:
        raise RuntimeError("staged output identity/size refused")
    temporary = name + ".tmp"
    descriptor = os.open(temporary, os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,
        0o600, dir_fd=directory_descriptor)
    try:
        position = 0
        while position < len(payload):
            written = os.write(descriptor, payload[position:])
            if written <= 0:
                raise OSError("staged output write progress")
            position += written
        os.fsync(descriptor)
        opened = os.fstat(descriptor)
        visible = os.stat(temporary, dir_fd=directory_descriptor, follow_symlinks=False)
        if (opened.st_dev, opened.st_ino) != (visible.st_dev, visible.st_ino):
            raise RuntimeError("staged output identity changed")
        if sys.platform == "win32":  # an open file cannot be renamed there
            descriptor = os.close(descriptor)
        os.replace(temporary, name, src_dir_fd=directory_descriptor,
            dst_dir_fd=directory_descriptor)
        os.fsync(directory_descriptor)
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _archive_compute_generation(
    session: Path,
    transaction_descriptor: int,
    transaction_identity: tuple[int, int, int],
    intent: dict,
) -> dict:
    """Run ASR/MT once per durable generation, with no purge authority."""
    if (
        tuple(intent.get("transaction_identity") or ()) != transaction_identity
        or _diarization_directory_identity(os.fstat(transaction_descriptor))
        != transaction_identity
    ):
        raise ArchivePublicationCorrupt("archive transaction directory changed")
    for name, expected in intent["snapshot_identities"].items():
        if _file_identity_at(transaction_descriptor, name) != tuple(expected):
            raise ArchivePublicationCorrupt(
                f"archive staged source {name} changed"
            )
    if intent["phase"] == "computed":
        return intent
    import archive_regen

    # Anchor every legacy Path/open in archive_regen to the retained no-follow
    # descriptor. A purge may unlink this directory while inference runs, but
    # neither a swapped pathname nor a recreated session can receive output.
    # An explicit retained descriptor path anchors reads without changing the
    # process-global cwd shared by unrelated post-job threads.
    stage_path = session / ARCHIVE_TRANSACTION_DIR
    def open_input(name):
        opened = _archive_open_regular_at(transaction_descriptor, name, required=False)
        if opened is None:
            raise FileNotFoundError(name)
        return os.fdopen(opened[0], "r", encoding="utf-8")
    def staged_audio(_session, channel, start, end):
        # These are immutable authenticated generation copies, not a new
        # live capture authority lookup inside the temporary directory.
        copied_state = json.loads(_read_diarization_source(transaction_descriptor, "session.json"))
        snapshot_state = {"channel_sample_counts": copied_state.get("channel_sample_counts", {})}
        return _finalize_audio_snapshot_at(transaction_descriptor, snapshot_state,
            channel, start, end, pad_sec=FINALIZE_PAD_SECONDS,
            start_sample_exact=None, end_sample_exact=None)[0]
    def write_output(name, payload):
        _write_stage_output_at(transaction_descriptor, name, payload)
    def fence_library_path(name, expected_file):
        # term_variants still requires a pathname. This is an explicit
        # before/after identity-fenced library boundary, not openat proof.
        root_fd, root_identity = _open_private_directory(session, label="archive path owner")
        try:
            if root_identity != tuple(intent["directory_identity"]):
                raise ArchiveSourceChanged("archive path owner changed")
            visible = os.stat(ARCHIVE_TRANSACTION_DIR, dir_fd=root_fd, follow_symlinks=False)
            if _diarization_directory_identity(visible) != transaction_identity:
                raise ArchiveSourceChanged("archive library stage path changed")
            opened, _ = _open_private_directory_at(root_fd, ARCHIVE_TRANSACTION_DIR,
                label="archive library stage")
            try:
                if _file_identity_at(opened, name) != expected_file:
                    raise ArchiveSourceChanged("archive library input path changed")
            finally:
                os.close(opened)
        finally:
            os.close(root_fd)
    with contextlib.ExitStack():
        pass
        # Both core writers are atomic. If a kill/ENOSPC happened after they
        # landed but before the small computed-intent replacement, validate
        # and reuse them instead of repeating non-idempotent model work.
        core_ready = all(
            _file_identity_at(transaction_descriptor, name) is not None
            for name in ("transcript_archive.txt", "archive_manifest.json")
        )
        if core_ready:
            try:
                _archive_validate_output(
                    transaction_descriptor, "transcript_archive.txt"
                )
                _archive_validate_output(
                    transaction_descriptor, "archive_manifest.json"
                )
                manifest = json.loads(
                    _read_diarization_projection_at(
                        transaction_descriptor, "archive_manifest.json"
                    ).decode("utf-8")
                )
                core_ready = (
                    isinstance(manifest, dict)
                    and manifest.get("schema_version") == 1
                    and isinstance(manifest.get("utterances"), list)
                )
            except (RuntimeError, UnicodeDecodeError, json.JSONDecodeError):
                core_ready = False
        if not core_ready:
            archive_regen.run(str(stage_path), input_opener=open_input,
                load_audio=staged_audio, output_writer=write_output)
        if intent["term_learning"]:
            import term_variants

            if _file_identity_at(
                transaction_descriptor, "archive_term_candidates.json"
            ) is None:
                exact_input = _file_identity_at(transaction_descriptor, "transcript_archive.txt")
                fence_library_path("transcript_archive.txt", exact_input)
                candidates = term_variants.detect_and_merge_session(
                    str(stage_path / "transcript_archive.txt"), session.name
                )
                fence_library_path("transcript_archive.txt", exact_input)
                write_output("archive_term_candidates.json",
                    (json.dumps({
                        "schema_version": 1,
                        "source": "transcript_archive.txt",
                        "candidate_count": len(candidates),
                        "human_verified": False,
                        "production_glossary_admission": False,
                        "candidates": candidates,
                    }, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
                )
    output_names = ["transcript_archive.txt", "archive_manifest.json"]
    if intent["term_learning"]:
        output_names.append("archive_term_candidates.json")
    outputs = {}
    output_digests = {}
    for name in output_names:
        identity, digest = _archive_validate_output(transaction_descriptor, name)
        outputs[name] = identity
        output_digests[name] = digest
    for name, expected in intent["snapshot_identities"].items():
        if _file_identity_at(transaction_descriptor, name) != tuple(expected):
            raise ArchivePublicationCorrupt(
                f"archive staged source {name} changed during inference"
            )
    computed = {**intent, "phase": "computed", "outputs": outputs,
                "output_digests": output_digests}
    if _diarization_directory_identity(os.fstat(transaction_descriptor)) != transaction_identity:
        raise ArchivePublicationCorrupt("archive transaction directory changed")
    _archive_write_intent(transaction_descriptor, computed, replace=True)
    return computed


def _archive_publish_generation(session: Path, intent: dict) -> None:
    """Revalidate exact authority and converge with identity checks/renames only."""
    session_id = session.name
    if intent.get("phase") != "computed":
        raise ArchivePublicationCorrupt("archive generation is not computed")
    with session_lifecycle.artifact_producer(session_id):
        session_descriptor, session_identity = _open_private_directory(
            session, label="archive session directory"
        )
        try:
            _archive_state_at(session_descriptor, session_id)
            if tuple(intent["directory_identity"]) != session_identity:
                raise ArchiveSourceChanged("archive session directory changed")
            try:
                transaction_descriptor, transaction_identity = _open_private_directory_at(
                    session_descriptor,
                    ARCHIVE_TRANSACTION_DIR,
                    label="archive publication directory",
                )
            except DiarizationPublicationCorrupt as exc:
                raise ArchivePublicationCorrupt(
                    "archive publication directory is unsafe"
                ) from exc
            publication_scope = contextlib.ExitStack()
            try:
                current_intent = _archive_read_intent(transaction_descriptor)
                if current_intent != intent or tuple(intent["transaction_identity"]) != transaction_identity:
                    raise ArchivePublicationCorrupt("archive generation intent changed")
                for name, expected in intent["sources"].items():
                    if _file_identity_at(session_descriptor, name) != tuple(expected):
                        raise ArchiveSourceChanged(f"archive source {name} changed")
                pass
                for name, expected_output in intent["outputs"].items():
                    current = _file_publication_identity_at(session_descriptor, name)
                    staged = _file_publication_identity_at(transaction_descriptor, name)
                    original = intent["originals"].get(name)
                    if current == tuple(expected_output) and staged is None:
                        continue
                    if (
                        current != (tuple(original) if original is not None else None)
                        or staged != tuple(expected_output)
                    ):
                        raise ArchivePublicationCorrupt(
                            f"archive publication generation conflict for {name}"
                        )
                    os.replace(
                        name,
                        name,
                        src_dir_fd=transaction_descriptor,
                        dst_dir_fd=session_descriptor,
                    )
                    _fsync_descriptor(session_descriptor)
            finally:
                try:
                    publication_scope.close()
                finally:
                    os.close(transaction_descriptor)
        finally:
            os.close(session_descriptor)


def archive_generation_prepared(session: Path) -> bool:
    """Whether a durable archive generation still needs convergence."""
    try:
        descriptor, _identity = _open_private_directory(
            session, label="archive session directory"
        )
        try:
            _archive_state_at(descriptor, session.name)
            owner_identity = _diarization_directory_identity(os.fstat(descriptor))
            names = [ARCHIVE_TRANSACTION_DIR]
            with os.scandir(descriptor) as entries:
                for examined, entry in enumerate(entries, start=1):
                    if examined > DIARIZATION_ORPHAN_SCAN_LIMIT:
                        break
                    if _ARCHIVE_WORK_NAME.fullmatch(entry.name):
                        names.append(entry.name)
            for name in names:
                try:
                    transaction, transaction_identity = _open_private_directory_at(
                        descriptor,
                        name,
                        label="archive publication directory",
                    )
                except DiarizationPublicationCorrupt:
                    continue
                try:
                    intent = _archive_read_intent(transaction)
                    if (
                        intent.get("session_id") == session.name
                        and tuple(intent.get("directory_identity") or ())
                        == owner_identity
                        and tuple(intent.get("transaction_identity") or ())
                        == transaction_identity
                    ):
                        return True
                finally:
                    os.close(transaction)
            return False
        finally:
            os.close(descriptor)
    except Exception:
        return False


def cleanup_completed_archive_publication(session: Path) -> bool:
    """Remove retained archive inputs only after parent state is durable."""
    with session_lifecycle.artifact_producer(session.name):
        descriptor, _identity = _open_private_directory(
            session, label="archive session directory"
        )
        try:
            raw = _read_diarization_source(descriptor, "session.json")
            state = json.loads(raw.decode("utf-8"))
            if (
                state.get("session_id") != session.name
                or (state.get("post_jobs") or {}).get("archive") != "complete"
            ):
                return False
            transaction, transaction_identity = _open_private_directory_at(
                descriptor,
                ARCHIVE_TRANSACTION_DIR,
                label="archive publication directory",
            )
            try:
                intent = _archive_read_intent(transaction)
                if (intent.get("phase") != "computed"
                        or tuple(intent.get("directory_identity") or ()) != _identity
                        or tuple(intent.get("transaction_identity") or ()) != transaction_identity):
                    return False
                for name, expected in intent["outputs"].items():
                    if (
                        _file_publication_identity_at(descriptor, name) != tuple(expected)
                        or _file_identity_at(transaction, name) is not None
                    ):
                        return False
            finally:
                os.close(transaction)
            pass
            return _archive_remove_work_at(
                descriptor,
                ARCHIVE_TRANSACTION_DIR,
                expected_identity=transaction_identity,
            )
        finally:
            os.close(descriptor)


def _quarantine_archive_publication(session: Path) -> None:
    try:
        with session_lifecycle.artifact_producer(session.name):
            descriptor, _identity = _open_private_directory(
                session, label="archive session directory"
            )
            try:
                try:
                    os.stat(
                        ARCHIVE_QUARANTINE_DIR,
                        dir_fd=descriptor,
                        follow_symlinks=False,
                    )
                    return
                except FileNotFoundError:
                    pass
                os.rename(
                    ARCHIVE_TRANSACTION_DIR,
                    ARCHIVE_QUARANTINE_DIR,
                    src_dir_fd=descriptor,
                    dst_dir_fd=descriptor,
                )
                _fsync_descriptor(descriptor)
            finally:
                os.close(descriptor)
    except (OSError, DiarizationPublicationCorrupt, session_lifecycle.SessionPurged,
            session_lifecycle.SessionWorkBusy):
        return


def run_archive(session: Path, *, term_learning: bool = False) -> None:
    """Crash-convergent archive regeneration whose model work never blocks purge."""
    session = session.resolve()
    with session_lifecycle.exclusive_operation(session.name, "archive"):
        transaction_descriptor, transaction_identity, intent = (
            _archive_prepare_generation(session, term_learning=term_learning)
        )
        try:
            intent = _archive_compute_generation(
                session, transaction_descriptor, transaction_identity, intent
            )
        except OSError:
            if session_lifecycle.is_tombstoned(session.name):
                raise session_lifecycle.SessionPurged(
                    "session artifact production is fenced"
                ) from None
            raise
        finally:
            os.close(transaction_descriptor)
        _archive_publish_generation(session, intent)


def run_full_retranscribe(session: Path) -> None:
    """Decode the whole recording once and publish `transcript_full.jsonl`.

    The decode and translation hold no session lease (model work never blocks
    purge); only the atomic publication does. Skipped/disabled outcomes write
    nothing, and any failure raises (exit 1 -> "failed"); the live-text
    documents are unaffected.
    """
    import full_retranscribe

    session_id = session.name
    state = json.loads((session / "session.json").read_text(encoding="utf-8"))
    if (state.get("post_jobs") or {}).get("full_retranscribe") != "deferred":
        print("[post-job] full_retranscribe is not deferred; nothing to do", flush=True)
        return

    def publish(path: Path, text: str) -> None:
        with session_lifecycle.artifact_producer(session_id):
            full_retranscribe._atomic_write(path, text)

    result = full_retranscribe.run(str(session), writer=publish)
    print(f"[post-job] full_retranscribe: {result}", flush=True)


def run_vad_recovery(session: Path) -> None:
    """Plan 16 (2026-08-19) §4, WP-VM4: dispatches to `vad_recovery.run()` --
    WP-VM1 (candidate selection) -> WP-VM2 (recovery decode, unmodified
    safety ladder) -> WP-VM3 (new-file output), in that order, all inside
    `vad_recovery.run()` itself.

    UNLIKE `run_archive` above, `vad_recovery.run()` does NOT raise when its
    flag is off -- by design (its own docstring: "never raises... Returns a
    small summary dict"), so it no-ops to `{"enabled": False, ...}` rather
    than refusing loudly. That means this function, unlike every sibling
    `run_<kind>` in this file, DOES need its own explicit flag check --
    otherwise a stray/manual invocation with MALBIT_VAD_RECOVERY unset would
    silently report a successful job that produced no artifact, and the
    post-condition check below would (correctly) raise, but with a
    misleading "produced no artifact" message instead of the real reason.
    This mirrors `run_open_items`'s own `config.artifact_enabled` explicit
    check (this file's other precedent for a worker that must gate itself),
    not `run_archive`'s implicit-via-callee-raise shape.

    Post-condition check matches `run_archive`'s/`run_diarization`'s own
    shape exactly: a job that reports "complete" must have actually produced
    its artifact. `transcript_recovered.txt` is checked (the human-readable
    projection, and the artifact named in `job_scheduler.POST_JOB_ARTIFACTS`)
    -- `vad_recovery.run()` writes it unconditionally once past the flag
    check, even for zero recovered candidates (an empty-but-real projection,
    not a missing file), so this check is a genuine no-artifact guard, not a
    zero-candidates false positive. transcript.txt/utterances.jsonl are never
    touched by this path; see vad_recovery.py's own module docstring."""
    import vad_recovery

    if not vad_recovery.vad_recovery_enabled():
        raise RuntimeError("MALBIT_VAD_RECOVERY is off")
    try:
        vad_recovery.run_transaction(str(session))
    except vad_recovery.VadRecoverySourceChanged as exc:
        raise VadRecoverySourceChanged(str(exc)) from exc
    except vad_recovery.VadRecoveryNotEligible as exc:
        raise VadRecoveryNotEligible(str(exc)) from exc
    except vad_recovery.VadRecoveryPublicationCorrupt as exc:
        raise VadRecoveryPublicationCorrupt(str(exc)) from exc
    except vad_recovery.VadRecoveryRetryable as exc:
        raise VadRecoveryRetryable(str(exc)) from exc
    if not (session / "transcript_recovered.txt").is_file():
        raise RuntimeError("vad recovery produced no artifact")


def _meeting_memory_read_regular_at(
    directory_descriptor: int, name: str, *, required: bool,
) -> bytes | None:
    flags = (
        os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(name, flags, dir_fd=directory_descriptor)
    except FileNotFoundError:
        if required:
            raise MeetingMemoryRetryable(
                f"meeting-memory source {name} is missing") from None
        return None
    except OSError as exc:
        raise MeetingMemoryRetryable(
            f"meeting-memory source {name} is unavailable") from exc
    try:
        before = os.fstat(descriptor)
        limit = MEETING_MEMORY_SOURCE_LIMITS[name]
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                or before.st_size > limit):
            raise MeetingMemoryRetryable(
                f"meeting-memory source {name} is unsafe or oversized")
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(descriptor, min(64 * 1024, limit + 1 - total)):
            total += len(chunk)
            if total > limit:
                raise MeetingMemoryRetryable(
                    f"meeting-memory source {name} is oversized")
            chunks.append(chunk)
        after = os.fstat(descriptor)
        if (_diarization_file_identity(before) != _diarization_file_identity(after)
                or total != after.st_size):
            raise MeetingMemorySourceChanged(
                f"meeting-memory source {name} changed while snapshotting")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _meeting_memory_assert_bounded_json_text(text: str, *, source: str) -> None:
    """Reject structural JSON bombs iteratively before recursive decoding."""
    depth = 0
    nodes = 0
    in_string = False
    escaped = False
    for character in text:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            nodes += 1
            if depth > MEETING_MEMORY_JSON_MAX_DEPTH:
                raise MeetingMemoryRetryable(
                    f"meeting-memory {source} is too deeply nested")
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise MeetingMemoryRetryable(
                    f"meeting-memory {source} has invalid JSON structure")
        elif character in ",:":
            nodes += 1
        if nodes > MEETING_MEMORY_JSON_MAX_NODES:
            raise MeetingMemoryRetryable(
                f"meeting-memory {source} exceeds the JSON node bound")
    if depth != 0:
        raise MeetingMemoryRetryable(
            f"meeting-memory {source} has invalid JSON structure")


def _open_items_decisions_for_memory(
    session: Path, *, decisions_raw: bytes | None = None,
) -> list[dict] | None:
    """Strictly reduce a bounded session-owned decision-ledger snapshot."""
    from decision_ledger import expand_reconciliation_batches, reduce_events

    if decisions_raw is None:
        descriptor = os.open(session, _directory_open_flags())
        try:
            decisions_raw = _meeting_memory_read_regular_at(
                descriptor, "decisions.jsonl", required=False) or b""
        finally:
            os.close(descriptor)
    try:
        text = decisions_raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise MeetingMemoryRetryable(
            "meeting-memory decision ledger is not UTF-8") from exc
    events = []
    for index, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        if index > MEETING_MEMORY_JSON_MAX_NODES:
            raise MeetingMemoryRetryable(
                "meeting-memory decision ledger has too many rows")
        _meeting_memory_assert_bounded_json_text(
            line, source=f"decision ledger row {index}")
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise MeetingMemoryRetryable(
                f"meeting-memory decision ledger row {index} is corrupt") from exc
        if not isinstance(event, dict):
            raise MeetingMemoryRetryable(
                f"meeting-memory decision ledger row {index} is invalid")
        events.append(event)
    try:
        decisions = list(reduce_events(expand_reconciliation_batches(events)).values())
    except Exception as exc:
        raise MeetingMemoryRetryable(
            "meeting-memory decision ledger cannot be reduced") from exc
    if not decisions:
        return None
    rows = []
    for decision in decisions:
        if decision.session_id != session.name:
            raise MeetingMemoryPublicationCorrupt(
                "meeting-memory decision belongs to a different session")
        field = decision.fields.get("what_needs_to_happen")
        rows.append(
            {
                "session_id": decision.session_id,
                "kind": decision.kind,
                "item": decision.text,
                "what_needs_to_happen": field.value if field and field.value else "",
            }
        )
    return rows


def _meeting_memory_catalog_identity(path: str) -> tuple[int, int, int, int]:
    try:
        metadata = os.lstat(path)
    except OSError as exc:
        raise MeetingMemoryPublicationCorrupt(
            "meeting-memory catalog authority is unavailable") from exc
    if (not stat.S_ISREG(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode)
            or metadata.st_nlink != 1):
        raise MeetingMemoryPublicationCorrupt(
            "meeting-memory catalog authority is unsafe")
    return metadata.st_dev, metadata.st_ino, metadata.st_mode, metadata.st_nlink


def _meeting_memory_source_snapshot(session: Path, *, require_request: bool = False):
    import meeting_memory
    import minutes as minutes_mod

    try:
        descriptor = os.open(session, _directory_open_flags())
    except OSError as exc:
        raise MeetingMemoryRetryable(
            "meeting-memory session directory is unavailable") from exc
    try:
        directory_identity = _diarization_directory_identity(os.fstat(descriptor))
        state_raw = _meeting_memory_read_regular_at(
            descriptor, "session.json", required=True)
        try:
            state_text = state_raw.decode("utf-8")
            _meeting_memory_assert_bounded_json_text(
                state_text, source="session authority")
            state = json.loads(state_text)
        except (UnicodeDecodeError, json.JSONDecodeError, AttributeError,
                RecursionError) as exc:
            raise MeetingMemoryRetryable(
                "meeting-memory session authority is unavailable") from exc
        if not isinstance(state, dict) or state.get("session_id") != session.name:
            raise MeetingMemoryPublicationCorrupt(
                "meeting-memory session identity does not match its directory")
        from storage_v3 import post_job_requested, summary_choice_ready
        if not summary_choice_ready(state):
            raise MeetingMemoryNotEligible("meeting summary must resolve before creating memory")
        if (state.get("post_jobs") or {}).get("meeting_memory") != "deferred":
            raise MeetingMemoryNotEligible(
                "meeting_memory is not deferred for this session identity")
        if require_request and not post_job_requested(state, "meeting_memory"):
            raise MeetingMemoryNotEligible("meeting-memory per-meeting request is missing")
        decisions_raw = _meeting_memory_read_regular_at(
            descriptor, "decisions.jsonl", required=False) or b""
        decisions = _open_items_decisions_for_memory(
            session, decisions_raw=decisions_raw)
        minutes_artifact = None
        if (state.get("post_jobs") or {}).get("minutes") == "complete":
            try:
                minutes_artifact = minutes_mod.load_verified_minutes_artifact(
                    str(session))
            except Exception as exc:
                raise MeetingMemoryPublicationCorrupt(
                    "meeting-memory minutes authority is invalid") from exc
        prepared = meeting_memory.prepare_generation(
            str(session),
            session.name,
            program=str(state.get("project_id") or "") or None,
            minutes_result=minutes_artifact,
            # Prefer the richer strict minutes authority once it exists.
            # Open-items remains the deterministic fallback for sessions
            # where minutes was disabled, failed, or produced no artifact.
            open_items_decisions=(None if minutes_artifact else decisions),
        )
        try:
            current_identity = _diarization_directory_identity(
                os.stat(session, follow_symlinks=False))
        except OSError as exc:
            raise MeetingMemorySourceChanged(
                "meeting-memory session directory changed") from exc
        if current_identity != directory_identity:
            raise MeetingMemorySourceChanged(
                "meeting-memory session directory changed")
        return {
            "directory_identity": directory_identity,
            "state_sha256": hashlib.sha256(state_raw).hexdigest(),
            "decisions_sha256": hashlib.sha256(decisions_raw).hexdigest(),
            "prepared": prepared,
        }
    finally:
        os.close(descriptor)


def run_meeting_memory(session: Path, *, managed_request: bool = False) -> None:
    """Crash-convergent meeting-memory generation with split purge leases."""
    import meeting_memory

    if not managed_request and not meeting_memory.meeting_memory_enabled():
        raise MeetingMemoryNotEligible("saved meeting-memory preference is off")
    lexical = os.path.abspath(os.fspath(session))
    if os.path.realpath(lexical) != lexical:
        raise MeetingMemoryPublicationCorrupt(
            "meeting-memory session path contains a symlink or alias")
    session = Path(lexical)
    catalog_path = meeting_memory.default_db_path()
    try:
        # Registry I/O is bounded but belongs outside the purge lease. The
        # in-process cache makes subsequent core opens constant-time here.
        meeting_memory.register_catalog_path(catalog_path)
        with session_lifecycle.exclusive_operation(
            session.name, "meeting_memory"
        ):
            with session_lifecycle.artifact_producer(session.name):
                admitted = _meeting_memory_source_snapshot(session, require_request=managed_request)
                prior = meeting_memory.read_committed_receipt(
                    session.name,
                    authority=admitted["prepared"].authority,
                    db_path=catalog_path,
                    db_timeout_seconds=MEETING_MEMORY_DB_LEASE_TIMEOUT_SECONDS,
                )
                catalog_identity = _meeting_memory_catalog_identity(catalog_path)

            rows = None
            if prior is None:
                rows = meeting_memory.extract_prepared_rows(admitted["prepared"])

            with session_lifecycle.artifact_producer(session.name):
                current = _meeting_memory_source_snapshot(session, require_request=managed_request)
                if (
                    current["directory_identity"] != admitted["directory_identity"]
                    or current["state_sha256"] != admitted["state_sha256"]
                    or current["decisions_sha256"] != admitted["decisions_sha256"]
                    or current["prepared"] != admitted["prepared"]
                ):
                    raise MeetingMemorySourceChanged(
                        "meeting-memory source authority changed during extraction")
                if meeting_memory.default_db_path() != catalog_path:
                    raise MeetingMemorySourceChanged(
                        "meeting-memory catalog path changed during extraction")
                if _meeting_memory_catalog_identity(catalog_path) != catalog_identity:
                    raise MeetingMemoryPublicationCorrupt(
                        "meeting-memory catalog identity changed during extraction")
                receipt = meeting_memory.read_committed_receipt(
                    session.name,
                    authority=admitted["prepared"].authority,
                    db_path=catalog_path,
                    db_timeout_seconds=MEETING_MEMORY_DB_LEASE_TIMEOUT_SECONDS,
                )
                if receipt is None:
                    if rows is None:
                        raise MeetingMemoryPublicationCorrupt(
                            "meeting-memory exact receipt disappeared")
                    receipt = meeting_memory.commit_generation(
                        admitted["prepared"], rows, db_path=catalog_path,
                        db_timeout_seconds=MEETING_MEMORY_DB_LEASE_TIMEOUT_SECONDS,
                    )
                verified = meeting_memory.read_committed_receipt(
                    session.name,
                    authority=admitted["prepared"].authority,
                    db_path=catalog_path,
                    db_timeout_seconds=MEETING_MEMORY_DB_LEASE_TIMEOUT_SECONDS,
                )
                if verified is None or verified != receipt:
                    raise MeetingMemoryPublicationCorrupt(
                        "meeting-memory committed receipt could not be verified")
        print(
            f"[meeting-memory] committed {receipt.row_count} row(s) for {session.name}",
            flush=True,
        )
    except (MeetingMemorySourceChanged, MeetingMemoryNotEligible,
            MeetingMemoryPublicationCorrupt, MeetingMemoryRetryable):
        raise
    except (meeting_memory.MeetingMemoryReceiptMismatchError,
            meeting_memory.MeetingMemorySchemaError) as exc:
        raise MeetingMemoryPublicationCorrupt(str(exc)) from exc
    except meeting_memory.MeetingMemoryRetryableError as exc:
        raise MeetingMemoryRetryable(str(exc)) from exc


def main(argv: list[str]) -> int:
    if len(argv) < 3 or len(argv) % 2 == 0:
        raise SystemExit("invalid post-job invocation")
    options = dict(zip(argv[3::2], argv[4::2]))
    if len(options) * 2 != len(argv) - 3 or options.keys() - {
        "--document-languages", "--managed-parent-pid",
    }:
        raise SystemExit("invalid post-job invocation")
    parent_pid = _managed_parent_pid(options.get("--managed-parent-pid"))
    _start_parent_death_watchdog(parent_pid)
    if parent_pid is not None:
        from ollama_broker_transport import install_control_from_env

        install_control_from_env()
    if "--document-languages" in options:
        import config

        languages = options["--document-languages"]
        if languages not in config.DOC_LANG_CHOICES:
            raise SystemExit("invalid document languages")
        config.set_document_langs(languages, persist=False)
    argv = argv[:3]
    session_id = Path(os.path.abspath(argv[2])).name
    try:
        # These runners own short admission/publication leases internally;
        # their model work never blocks purge.
        if argv[1] in {
            "summary", "diarization", "finalize", "minutes", "open_items", "archive",
            "vad_recovery", "meeting_memory", "full_retranscribe",
        }:
            return _main_admitted(argv, managed=parent_pid is not None)
        with session_lifecycle.artifact_producer(session_id):
            return _main_admitted(argv)
    except (
        session_lifecycle.SessionPurged,
        session_lifecycle.SessionWorkBusy,
    ) as fence:
        # One exit code for a purge and for a busy lock: the log must say which
        # (class, reason, lock bucket and mode; no meeting content).
        print(
            "[post-job] session artifact production is fenced: "
            f"{session_lifecycle.failure_reason(fence)}; kind={argv[1]}; "
            f"lock={getattr(fence, 'bucket', '-')}",
            flush=True,
        )
        return 3
    except EmptyRecording:
        return SUMMARY_EMPTY_RECORDING_EXIT_CODE
    except SummarySourceChanged as exc:
        print(f"[post-job] retryable summary input change: {exc}", flush=True)
        return SUMMARY_RETRYABLE_EXIT_CODE
    except SummaryNotEligible as exc:
        print(f"[post-job] summary is no longer eligible: {exc}", flush=True)
        return SUMMARY_NOT_ELIGIBLE_EXIT_CODE
    except MinutesSourceChanged as exc:
        print(f"[post-job] retryable minutes input change: {exc}", flush=True)
        return SUMMARY_RETRYABLE_EXIT_CODE
    except MinutesNotEligible as exc:
        print(f"[post-job] minutes is no longer eligible: {exc}", flush=True)
        return SUMMARY_NOT_ELIGIBLE_EXIT_CODE
    except MinutesRetryable as exc:
        print(f"[post-job] retryable minutes failure: {exc}", flush=True)
        return SUMMARY_RETRYABLE_EXIT_CODE
    except MinutesPublicationCorrupt as exc:
        import minutes as minutes_mod

        try:
            minutes_mod.quarantine_minutes_publication(
                os.path.abspath(argv[2]))
        except Exception as quarantine_exc:
            # Quarantine is best-effort evidence retention.  A hostile
            # control entry must not turn a classified corrupt generation
            # back into generic exit 1 / infinite retry.
            print(
                f"[post-job] minutes quarantine failed: {quarantine_exc}",
                flush=True,
            )
        print(f"[post-job] minutes publication is corrupt: {exc}", flush=True)
        return DIARIZATION_PUBLICATION_CORRUPT_EXIT_CODE
    except OpenItemsSourceChanged as exc:
        print(f"[post-job] retryable open-items input change: {exc}", flush=True)
        return SUMMARY_RETRYABLE_EXIT_CODE
    except OpenItemsNotEligible as exc:
        print(f"[post-job] open_items is no longer eligible: {exc}", flush=True)
        return SUMMARY_NOT_ELIGIBLE_EXIT_CODE
    except OpenItemsRetryable as exc:
        print(f"[post-job] retryable open-items failure: {exc}", flush=True)
        return SUMMARY_RETRYABLE_EXIT_CODE
    except OpenItemsPublicationCorrupt as exc:
        import open_items_transaction

        with contextlib.suppress(Exception):
            open_items_transaction.quarantine_generation(
                os.path.abspath(argv[2]))
        print(f"[post-job] open-items publication is corrupt: {exc}", flush=True)
        return DIARIZATION_PUBLICATION_CORRUPT_EXIT_CODE
    except DiarizationSourceChanged as exc:
        print(f"[post-job] retryable diarization input change: {exc}", flush=True)
        return SUMMARY_RETRYABLE_EXIT_CODE
    except DiarizationNotEligible as exc:
        print(f"[post-job] diarization is no longer eligible: {exc}", flush=True)
        return SUMMARY_NOT_ELIGIBLE_EXIT_CODE
    except FinalizeSourceChanged as exc:
        print(f"[post-job] retryable finalize input change: {exc}", flush=True)
        return SUMMARY_RETRYABLE_EXIT_CODE
    except FinalizeTranslationCooling as exc:
        print(f"[finalize retry at] {exc.retry_at}", flush=True)
        return FINALIZE_TRANSLATION_COOLDOWN_EXIT_CODE
    except FinalizeNotEligible as exc:
        print(f"[post-job] finalize is no longer eligible: {exc}", flush=True)
        return SUMMARY_NOT_ELIGIBLE_EXIT_CODE
    except FinalizeGenerationCorrupt as exc:
        print(f"[post-job] finalize generation is corrupt: {exc}", flush=True)
        return DIARIZATION_PUBLICATION_CORRUPT_EXIT_CODE
    except ArchiveSourceChanged as exc:
        print(f"[post-job] retryable archive input change: {exc}", flush=True)
        return SUMMARY_RETRYABLE_EXIT_CODE
    except ArchiveNotEligible as exc:
        print(f"[post-job] archive is no longer eligible: {exc}", flush=True)
        return SUMMARY_NOT_ELIGIBLE_EXIT_CODE
    except ArchivePublicationCorrupt as exc:
        _quarantine_archive_publication(Path(argv[2]).resolve())
        print(f"[post-job] archive publication is corrupt: {exc}", flush=True)
        return DIARIZATION_PUBLICATION_CORRUPT_EXIT_CODE
    except VadRecoverySourceChanged as exc:
        print(f"[post-job] retryable VAD recovery input change: {exc}", flush=True)
        return SUMMARY_RETRYABLE_EXIT_CODE
    except VadRecoveryRetryable as exc:
        print(f"[post-job] retryable VAD recovery infrastructure failure: {exc}", flush=True)
        return SUMMARY_RETRYABLE_EXIT_CODE
    except VadRecoveryNotEligible as exc:
        print(f"[post-job] VAD recovery is no longer eligible: {exc}", flush=True)
        return SUMMARY_NOT_ELIGIBLE_EXIT_CODE
    except VadRecoveryPublicationCorrupt as exc:
        import vad_recovery

        vad_recovery.quarantine_vad_publication(Path(os.path.abspath(argv[2])))
        print(f"[post-job] VAD recovery publication is corrupt: {exc}", flush=True)
        return DIARIZATION_PUBLICATION_CORRUPT_EXIT_CODE
    except MeetingMemorySourceChanged as exc:
        print(f"[post-job] retryable meeting-memory source change: {exc}", flush=True)
        return SUMMARY_RETRYABLE_EXIT_CODE
    except MeetingMemoryRetryable as exc:
        print(f"[post-job] retryable meeting-memory failure: {exc}", flush=True)
        return SUMMARY_RETRYABLE_EXIT_CODE
    except MeetingMemoryNotEligible as exc:
        print(f"[post-job] meeting_memory is no longer eligible: {exc}", flush=True)
        return SUMMARY_NOT_ELIGIBLE_EXIT_CODE
    except MeetingMemoryPublicationCorrupt as exc:
        print(f"[post-job] meeting-memory authority is corrupt: {exc}", flush=True)
        return DIARIZATION_PUBLICATION_CORRUPT_EXIT_CODE
    except DiarizationPublicationCorrupt as exc:
        _quarantine_diarization_publication(Path(argv[2]).resolve())
        print(f"[post-job] diarization publication is corrupt: {exc}", flush=True)
        return DIARIZATION_PUBLICATION_CORRUPT_EXIT_CODE


def _main_admitted(argv: list[str], *, managed: bool = False) -> int:
    kinds = {
        "summary",
        "diarization",
        "finalize",
        "minutes",
        "open_items",
        "archive",
        "vad_recovery",
        "meeting_memory",
        "full_retranscribe",
    }
    if len(argv) != 3 or argv[1] not in kinds:
        raise SystemExit(
            "usage: post_job_runner.py "
            "summary|diarization|finalize|minutes|open_items|archive|vad_recovery|"
            "meeting_memory|full_retranscribe "
            "SESSION_DIR"
        )
    # 2026-08-06: the user's config file, applied here for the same reason
    # main.py applies it at ITS top -- and it has to be here, not at import,
    # because every sidecar module this file touches is imported lazily inside
    # the run_* functions below, and most MALBIT_* flags are read at module
    # import time.
    #
    # Artifact authorization reads the saved choice directly. Load the
    # remaining legacy preferences here for manual CLI and scheduled jobs.
    import config

    config.load()
    lexical_session = Path(os.path.abspath(argv[2]))
    if argv[1] == "vad_recovery":
        import vad_recovery

        try:
            session = vad_recovery.validated_session_path(argv[2])
        except vad_recovery.VadRecoveryPublicationCorrupt as exc:
            raise VadRecoveryPublicationCorrupt(str(exc)) from exc
    else:
        session = (
            lexical_session
            if argv[1] in {"meeting_memory", "minutes", "open_items", "full_retranscribe"}
            else lexical_session.resolve()
        )
    if (argv[1] not in {"summary", "minutes"}
            and not (session / "session.json").is_file()):
        raise SystemExit("session.json is missing")
    if argv[1] == "summary":
        run_summary(session)
    elif argv[1] == "diarization":
        run_diarization(session)
    elif argv[1] == "minutes":
        run_minutes(session)
    elif argv[1] == "open_items":
        run_open_items(session, require_deferred=True)
    elif argv[1] == "archive":
        run_archive(session)
    elif argv[1] == "vad_recovery":
        run_vad_recovery(session)
    elif argv[1] == "full_retranscribe":
        run_full_retranscribe(session)
    elif argv[1] == "meeting_memory":
        # Managed requests passed the scheduler's per-session check. The
        # worker still verifies the durable deferred state under its own lease.
        run_meeting_memory(session, managed_request=managed)
    else:
        run_finalize(session)
    # 2026-08-22: this CLI entry point doesn't go through main()'s own
    # startup (where session_store_v3.remediate_legacy_session_
    # permissions is wired) -- a manual run (archive/minutes/open_items/...)
    # writes real meeting content at the process umask otherwise. Found
    # live: 790 files world-readable after this session's own M-22 sweep
    # and 17-Aug archive regeneration, both run through this exact path.
    try:
        import session_store_v3

        session_store_v3.remediate_legacy_session_permissions(str(session))
    except Exception as e:
        print(f"[post-job] permission backfill skipped: {e}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
