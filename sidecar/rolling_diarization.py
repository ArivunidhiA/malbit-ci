"""Diarize the capture journal while the meeting runs, so Stop only does the tail.

The post-Stop job cuts the canonical PCM into 45 s windows (5 s overlap),
diarizes each, and stitches the window-local speaker ids into session ids
(post_job_runner.DiarizationStitch). Stitching is a left fold over windows, so
the first N windows can be folded while recording and the fold resumed later
with an identical result. This module does that:

* During recording, on the CPU lane (continuously, speech or not), one full
  window at a time whose every sample is already durably journaled.
* After every window the stitch state, the cursor and a digest of each audio
  block it covered are saved atomically to a private `diarization_partial.json`.
* At Stop the post-job validates that file against the final audio
  (`load_resume`) and diarizes only the windows after the cursor. If anything
  does not match it runs today's full pass.

Nothing here touches live ASR/MT: it uses at most MALBIT_DIARIZE_LIVE_THREADS
(default 2) ONNX threads, is an OPTIONAL arbiter job that live work cancels.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import stat
import threading
import time
from pathlib import Path

import post_job_runner
from resource_arbiter import LIVE_DIARIZATION_KIND, JobCancelled, JobDeferred

if os.name == "nt":  # no fchmod, pread or mode bits; see that module
    import windows_capture_os as os

LIVE_KIND = LIVE_DIARIZATION_KIND
ENABLED = os.environ.get("MALBIT_ROLLING_DIARIZE", "1") != "0"   # the one switch
PARTIAL_NAME = "diarization_partial.json"
VERSION = 1
LIVE_THREADS_DEFAULT = 2
POLL_SECONDS = 2.0                 # wait between checks for a full journaled window
QUIET_RETRY_SECONDS = 3.0          # after a cancelled / not-admitted window
ADMISSION_SECONDS = 2.0
FAILURE_BACKOFF_SECONDS = (2.0, 5.0, 10.0)
_MAX_STATE_BYTES = 256 * 1024 * 1024
_SAMPLE_BYTES = 2


def live_threads() -> int:
    try:
        return max(1, int(os.environ["MALBIT_DIARIZE_LIVE_THREADS"]))
    except (KeyError, ValueError):
        return LIVE_THREADS_DEFAULT


def _geometry() -> dict:
    return {
        "rate": post_job_runner.DIARIZATION_SAMPLE_RATE,
        "window": post_job_runner.DIARIZATION_WINDOW_SECONDS,
        "overlap": post_job_runner.DIARIZATION_OVERLAP_SECONDS,
    }


def _window_samples() -> int:
    geometry = _geometry()
    return geometry["window"] * geometry["rate"]


def _stride_samples() -> int:
    geometry = _geometry()
    return (geometry["window"] - geometry["overlap"]) * geometry["rate"]


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


# -- saved state ------------------------------------------------------------------

def _read_state(session_dir) -> dict | None:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(os.path.join(str(session_dir), PARTIAL_NAME), flags)
    except OSError:
        return None
    try:
        info = os.fstat(descriptor)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_size > _MAX_STATE_BYTES):
            return None
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            state = json.loads(handle.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    finally:
        os.close(descriptor)
    return state if isinstance(state, dict) else None


def _write_state(session_dir, state: dict) -> None:
    final = os.path.join(str(session_dir), PARTIAL_NAME)
    temporary = final + ".tmp"
    flags = (os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_CLOEXEC", 0)
             | getattr(os, "O_NOFOLLOW", 0))
    if os.name == "nt":  # a fresh file instead of truncating a stale one
        flags = (flags & ~os.O_TRUNC) | os.O_EXCL
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    descriptor = os.open(temporary, flags, 0o600)
    try:
        if os.name != "nt":  # inherits the session folder's access list
            os.fchmod(descriptor, 0o600)
        payload = json.dumps(state, separators=(",", ":")).encode("utf-8")
        view = memoryview(payload)
        while view:
            view = view[os.write(descriptor, view):]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(temporary, final)


def discard(session_dir) -> None:
    """Remove the partial state once the post-Stop job has published."""
    for name in (PARTIAL_NAME, PARTIAL_NAME + ".tmp"):
        try:
            os.unlink(os.path.join(str(session_dir), name))
        except OSError:
            pass


def _restore(state, session_id, channel, audio_name, read_bytes, limit_samples):
    """Validate a saved state against audio and rebuild it.

    `read_bytes(first, last)` returns the audio bytes of samples [first, last).
    Returns (stitch, covered_end, blocks) or None for any mismatch.
    """
    geometry = _geometry()
    try:
        if (state.get("v") != VERSION or state.get("session_id") != session_id
                or state.get("channel") != channel or state.get("audio") != audio_name
                or any(state.get(key) != value for key, value in geometry.items())):
            return None
        windows_done = state["windows_done"]
        covered_end = state["covered_end"]
        next_speaker = state["next_speaker"]
        if not all(type(v) is int and v >= 0 for v in (windows_done, covered_end, next_speaker)):
            return None
        if windows_done < 1:
            return None
        stride, window = _stride_samples(), _window_samples()
        if (covered_end != (windows_done - 1) * stride + window
                or state["next_start"] != windows_done * stride
                or covered_end > limit_samples):
            return None
        blocks = []
        previous = 0
        for end, digest in state["blocks"]:
            if type(end) is not int or end <= previous or not isinstance(digest, str):
                return None
            blocks.append((end, digest))
            previous = end
        if previous != covered_end or len(blocks) != windows_done:
            return None
        accepted = []
        for start, end, speaker in state["accepted"]:
            if (type(speaker) is not int or speaker < 0 or speaker >= next_speaker
                    or not isinstance(start, (int, float)) or not isinstance(end, (int, float))
                    or not 0 <= start < end <= covered_end / geometry["rate"] + 0.5):
                return None
            accepted.append((float(start), float(end), speaker))
        first = 0
        for end, digest in blocks:
            if _digest(read_bytes(first, end)) != digest:
                return None
            first = end
        stitch = post_job_runner.DiarizationStitch(accepted, next_speaker, windows_done)
        return stitch, covered_end, blocks
    except (KeyError, TypeError, ValueError, OSError):
        return None


def load_resume(session_dir, channel: str, audio_name: str, pcm_file):
    """At Stop: (stitch, next_start_sample, finished) when the saved windows
    are exactly a prefix of this audio, else None (run today's full pass)."""
    if not audio_name.endswith(".pcm"):
        return None
    state = _read_state(session_dir)
    if state is None:
        return None
    import numpy as np

    total = os.fstat(pcm_file.fileno()).st_size // _SAMPLE_BYTES
    raw = np.memmap(pcm_file, dtype="<i2", mode="r")
    try:
        restored = _restore(
            state, Path(session_dir).name, channel, audio_name,
            lambda first, last: raw[first:last].tobytes(), total,
        )
    finally:
        mmap = getattr(raw, "_mmap", None)
        if mmap is not None:
            mmap.close()
    if restored is None:
        return None
    stitch, covered_end, _blocks = restored
    return stitch, state["next_start"], covered_end >= total


# -- in-meeting worker ----------------------------------------------------------------

class RollingDiarization:
    """One meeting's in-recording diarization cursor plus its worker."""

    def __init__(self, session_id: str, session_dir: str, channel: str, *,
                 durable_end, diarize_fn=None, clock=time.monotonic):
        self.session_id = session_id
        self.session_dir = str(session_dir)
        self.channel = channel
        self.audio_name = f"{channel}.pcm"
        self._durable_end = durable_end       # () -> samples of this channel durably journaled
        self._diarize_fn = diarize_fn
        self.clock = clock
        self._closed = threading.Event()
        self._busy = threading.Lock()
        self._worker_running = False
        self._lock = threading.Lock()
        self.delays = 0
        self.retry_at = 0.0
        import rolling_summary_wiring as wiring
        self.gap = wiring.Gap("diarization", session_id, clock)
        self.stitch = post_job_runner.DiarizationStitch()
        self.covered_end = 0
        self.blocks: list[tuple[int, str]] = []
        self._resumed = False      # the saved state is checked by the worker, not by the caller

    # -- audio ------------------------------------------------------------------
    def _path(self) -> str:
        return os.path.join(self.session_dir, self.audio_name)

    def _available(self) -> int:
        """Samples that are durably journaled AND present in the file."""
        try:
            size = os.stat(self._path()).st_size // _SAMPLE_BYTES
            return max(0, min(int(self._durable_end()), size))
        except (OSError, TypeError, ValueError):
            return 0

    def _pread(self, first: int, last: int) -> bytes:
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(self._path(), flags)
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise OSError("capture PCM is not a private regular file")
            data = os.pread(descriptor, (last - first) * _SAMPLE_BYTES, first * _SAMPLE_BYTES)
        finally:
            os.close(descriptor)
        if len(data) != (last - first) * _SAMPLE_BYTES:
            raise OSError("capture PCM is shorter than the journaled length")
        return data

    def _resume_saved(self) -> None:
        state = _read_state(self.session_dir)
        if state is None:
            return
        restored = _restore(state, self.session_id, self.channel, self.audio_name,
                            self._pread, self._available())
        if restored is not None:
            self.stitch, self.covered_end, self.blocks = restored

    @property
    def next_start(self) -> int:
        return self.stitch.windows_done * _stride_samples()

    # -- one window -------------------------------------------------------------------
    def step(self, execute, quiet) -> str:
        """Try one window: idle | wait | ok | cancelled | failed."""
        if self._closed.is_set():
            return "idle"
        if not self._resumed:
            self._resumed = True
            self._resume_saved()
        if self.next_start + _window_samples() > self._available():
            self.gap.idle()
            return "wait"            # no full journaled window yet
        self.gap.want()
        if self.clock() < self.retry_at:
            self.gap.count("backoff")
            return "wait"
        # CPU lane: no speech gap and no idle model needed (the arbiter still
        # cancels it when a final arrives), so `quiet` is not consulted.
        if not self._busy.acquire(blocking=False):
            return "wait"
        try:
            try:
                self.gap.run(execute, self._operation)
            except JobCancelled:
                self.gap.cancelled(keep_size=True)
                self.retry_at = self.clock() + self.gap.retry_after(QUIET_RETRY_SECONDS)
                return "cancelled"
            except JobDeferred as error:       # not admitted: try again soon, no growing backoff
                self.gap.deferred(error)
                self.retry_at = self.clock() + QUIET_RETRY_SECONDS
                return "cancelled"
            except Exception as error:
                self.gap.count("failed")
                self.gap.count("failed." + type(error).__name__)
                print(f"[rolling-diarization] window skipped: {error}", flush=True)
                return self._backed_off()
            self.delays = 0
            self.retry_at = 0.0
            self.gap.finished()
            return "ok"
        finally:
            self._busy.release()

    def _backed_off(self) -> str:
        delay = FAILURE_BACKOFF_SECONDS[min(self.delays, len(FAILURE_BACKOFF_SECONDS) - 1)]
        self.delays += 1
        self.retry_at = self.clock() + delay
        return "failed"

    def _operation(self, cancel_event) -> None:
        import numpy as np

        start = self.next_start
        end = start + _window_samples()
        # Only [start, end) is read, and only after _available() proved it journaled.
        if end > self._available():
            raise OSError("window is not journaled yet")
        raw = self._pread(start, end)
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        block = raw[max(0, self.covered_end - start) * _SAMPLE_BYTES:]
        import diarize

        fn = self._diarize_fn or diarize.live_window
        # diarize() leaves per-window centroids in a module global that the
        # voiceprint matcher reads after Stop; this window must not set them.
        saved_centroids = getattr(diarize, "LAST_CENTROIDS", None)
        try:
            with diarize.thread_limit(live_threads()):
                self.stitch.add_window(start, pcm, fn)
        finally:
            if saved_centroids is not None:
                diarize.LAST_CENTROIDS = saved_centroids
        self.covered_end = end
        self.blocks.append((end, _digest(block)))
        self._save()

    def _save(self) -> None:
        state = {
            "v": VERSION, "session_id": self.session_id, "channel": self.channel,
            "audio": self.audio_name, **_geometry(),
            "windows_done": self.stitch.windows_done, "next_start": self.next_start,
            "covered_end": self.covered_end, "next_speaker": self.stitch.next_speaker,
            "accepted": [list(segment) for segment in self.stitch.accepted],
            "blocks": [list(block) for block in self.blocks],
        }
        _write_state(self.session_dir, state)

    # -- worker -------------------------------------------------------------------------
    def kick(self, execute, quiet, alive) -> None:
        """Start the worker if it is not running. It ends when `alive()` is
        False (Stop) or on close()."""
        with self._lock:
            if self._closed.is_set() or self._worker_running:
                return
            self._worker_running = True
        threading.Thread(
            target=self._loop, args=(execute, quiet, alive),
            daemon=True, name="rolling-diarization",
        ).start()

    def _loop(self, execute, quiet, alive) -> None:
        try:
            while not self._closed.is_set() and alive():
                try:
                    outcome = self.step(execute, quiet)
                except Exception as error:   # a worker that dies is not restarted while nobody speaks
                    print(f"[rolling-diarization] worker step failed: {error}", file=sys.stderr, flush=True)
                    outcome = "failed"
                self._closed.wait(0.05 if outcome == "ok" else POLL_SECONDS)
        finally:
            with self._lock:
                self._worker_running = False

    def close(self) -> None:
        self._closed.set()
