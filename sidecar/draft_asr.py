"""V22 (Meeting Plan V2): supervisor for the `speech-draft` Swift helper.

The helper wraps Apple's on-device SFSpeechRecognizer as a fast DRAFT ASR tier
(spec: docs/research/2026-07-14/03-realtime-streaming.md §7.2). This module only
supervises the child process and speaks its FROZEN wire protocol:

  spawn:  speech-draft --locale ko-KR   (or en-US)
  stdin:  framed binary; each frame =
            [u32 LE N = byte count of the PCM payload]
            [u64 LE session sample offset (SAMPLES since session start)]
            [N bytes int16 LE PCM @ 16 kHz mono]
  stdout: NDJSON lines: {"type":"ready"} | {"type":"volatile","t0":..,"t1":..,
          "text":".."} | {"type":"final","t0":..,"t1":..,"text":".."}
          (t0/t1 in session-audio seconds)
  stderr: log lines; fatal errors as "MALBIT_ERR <code> <reason>".

Availability mirrors vad_silero.SileroSpeechGate: a missing binary degrades to
available=False (logged once, every method a no-op) — the caller keeps the
Whisper-only pipeline. A crashing child is restarted up to 3 times total, then
the supervisor degrades and emits {"type":"draft_unavailable"} via on_event.

on_event(dict) is invoked from the READER THREAD for parsed NDJSON events; the
caller owns thread-hopping. Two classes of event are supervisor-internal and
never reach it (see _emit_from): TRANSCRIPT events from a retired child, which
would repaint a line the HUD has already taken down, and `ready` from a child
that is only PREHEATING, which announces a process that has not been fed a
frame. So `ready` means "a child that serves audio came up" — at most once per
such child; a warm-promoted one announced itself before it was promoted and
does not repeat. 100% local — the helper is on-device Apple ML.

2026-08-06 audit (L-6) — DOUBLE-BUFFERED CHILD.
Finalizing an utterance means closing the child's stdin, and Apple's analyzer
cannot be reused afterwards, so every boundary used to be a COLD respawn: the
old child had to fully exit before the new Popen even started, and the new one
then needed its own SpeechAnalyzer init before it could emit anything. Measured
on this machine with the real helper: 68-216 ms of analyzer init on a warm
system (544 ms on the first spawn of the day), on top of the outgoing child's
finalize-and-exit. The draft tier therefore went dark across exactly the moment
the NEXT speaker starts talking — the one moment it exists for.

So a WARM STANDBY child is kept preheated for the locale we expect next, and the
boundary promotes it instead of waiting. Explicit construction with standby=False
uses the single-child cold respawn — with ONE deliberate exception, since
the retirement ladder below applies on that path too: a cold-path child that
never exits on EOF is now forced out after RETIRE_GRACE_SEC and replaced,
whereas before it stayed `_active` forever and the draft tier went silently dead
with `available` still True. The kill switch is an escape from double-buffering,
not from being able to shut a wedged helper down. The standby is speculative
work and is treated as such — it never consumes the crash budget that protects
the ACTIVE child, and if preheating keeps failing the supervisor degrades to the
cold path rather than to no drafts.

PROCESS BUDGET (2026-08-06 follow-up review). At rest this costs ONE extra
helper: the active child and its preheated standby, 14 MB RSS measured. Around a
boundary a THIRD is briefly alive — the outgoing child, still finalizing the
utterance that just ended. That third one is the whole reason this file has an
ownership discipline rather than a hope:

  * the outgoing child is pushed onto `_retiring` the moment it stops being
    `_active`, so it is reachable and killable (it used to be reachable from
    nothing, and `stop()`'s kill ladder never saw it);
  * a short-lived reaper thread, started at the boundary, walks it out —
    RETIRE_GRACE_SEC to leave politely, then terminate, then SIGKILL
    (_reap_retired). It gets its own thread rather than riding the child's
    writer thread, because a writer parked inside `flush()` on a full pipe
    never reaches any `finally` — and that is the child that most needs
    forcing out;
  * the supervisor sweeps `_retiring` at every boundary and lets AT MOST ONE
    retiree hold that grace, SIGKILLing anything older. Per-child ladders alone
    were NOT enough: bounded lifetimes still overlap, and with a boundary every
    0.6 s they measured 3,4,5,6,7 live helpers. RETIRE_HARD_SEC applies to the
    newest one in the same sweep — note that it is therefore only evaluated
    WHEN A BOUNDARY COMES; the reaper thread, not this, is what bounds a
    retiree during silence;
  * `stop()` kills every retiring child outright and is bounded by a wall-clock
    deadline rather than by a per-thread timeout, so its cost does not grow
    with the number of boundaries the meeting ran;
  * `resource_usage()` sums ALL of them, so the arbiter is never told this tier
    costs less than it does.
"""
from __future__ import annotations

from startup_context import get_startup_context

import collections
import _thread
import json
import os
import struct
import subprocess
import threading
import time
from typing import Callable

import numpy as np
from pcm import CanonicalPCM16

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BIN = os.path.join(_REPO_ROOT, "audiocap", "speech-draft")
MAX_RESTARTS = 3  # total CRASH restarts before degrading to unavailable
# The helper's "MALBIT_ERR 12 assets_missing" exit: the OS speech assets for the
# locale are not installed and could not be installed. Restarting cannot help,
# so it degrades to finals-only at once instead of spending the crash budget.
ASSETS_MISSING_EXIT = 12
# A standby is a nice-to-have. Once preheat failures EXCEED this many (so the
# third one, at 2) we stop trying and fall back to the pre-L-6 cold respawn —
# never to no draft tier.
#
# Deliberately CUMULATIVE for the life of the process, and deliberately never
# reset (reviewed 2026-08-06: "three unrelated deaths across a long meeting
# permanently disable double-buffering — is that right?"). It is, because of
# what does and does not reach this counter. A standby the supervisor throws
# away on purpose — wrong locale, shutdown, a preheat skipped under thermal
# pressure — is not charged at all (see _discard_standby_locked and
# _preheat_locked). What is left is a standby the
# machine could not spawn or could not keep alive, three separate times, in one
# session. That is a statement about this machine, not about this moment, and
# the thing it degrades to is the fully supported pre-L-6 cold path: the draft
# tier keeps working and gives back one latency optimisation. A decaying budget
# would instead keep paying Popen and 14 MB, on a box already running
# whisper-large-v3-turbo plus an 8B LLM, into whatever condition just killed the
# last three — which is the failure mode worth avoiding of the two.
MAX_STANDBY_FAILURES = 2
# How long a RETIRED child (stdin closing, finalizing its last utterance) may
# take to leave of its own accord before its owner escalates. The real helper's
# finalize-and-exit measured ~0.6 s at a boundary; this is ~5x that, so a
# cooperative child is never killed mid-finalize, and a wedged one cannot
# outlive one utterance.
RETIRE_GRACE_SEC = 3.0
# Second line of defence, applied by the boundary sweep to the newest retiree
# (everything older is killed outright there regardless of age). It is only
# evaluated WHEN A BOUNDARY COMES -- there is no timer -- so it is not what
# bounds a retiree during silence; _reap_retired's own thread is. What this
# catches is a retiree whose reaper thread has itself been outlived by the
# next boundary or two.
RETIRE_HARD_SEC = 6.0
# stop() budgets, as WALL-CLOCK ceilings shared across all children/threads
# rather than per-item timeouts. Before this, `join(timeout=2)` per thread over
# a list that grew with every boundary made Stop -- which is on the user's
# critical path -- take a measured 26.1 s after six boundaries.
STOP_REAP_BUDGET_SEC = 0.5   # reaping processes already sent SIGKILL
STOP_JOIN_BUDGET_SEC = 2.0   # joining every reader/writer thread, in total
# A stop request must not wait forever for a lifecycle operation which happens
# to hold the supervisor lock.  Popen/thread creation normally takes a few
# milliseconds, but it is an operating-system boundary and therefore is not a
# proof of a bound.  On expiry stop() takes the fail-safe path: every child in
# the independent ownership registry is killed rather than preserving the
# active child's polite-finalization grace.
STOP_LOCK_BUDGET_SEC = 0.5
STOP_CHILD_LOCK_BUDGET_SEC = 0.1
STOP_SPAWN_BUDGET_SEC = 0.5
SAMPLE_RATE = 16_000
MAX_QUEUED_PCM_BYTES = SAMPLE_RATE * 2  # exactly one second of mono int16
# A helper may close stdout before its process exits.  That EOF is a terminal
# protocol failure, but the child gets one short grace period to finish before
# the supervisor forces it out.  Kept explicit so the adversarial lifecycle
# test can shrink time without weakening the production budget.
CHILD_EXIT_GRACE_SEC = 2.0
_SPAWN_CANCELLED = object()


def _close_quietly(stream) -> None:
    """close(), swallowing everything. Run on a throwaway thread when the
    caller cannot afford to block — see stop()."""
    try:
        if stream is not None:
            stream.close()
    except Exception:
        pass


def _close_process_streams(proc: subprocess.Popen) -> None:
    """Release all parent-side pipe descriptors for an exited helper."""
    for stream in (proc.stdout, proc.stderr, proc.stdin):
        _close_quietly(stream)


def _kill_reap_close(proc, *, timeout: float = 0.5) -> None:
    """Dispose of an unpublished/cancelled child without leaving a zombie.

    No worker owns these streams yet, so synchronous close cannot contend with
    a reader or writer.  The wait is finite because this also runs when Stop
    cancels a spawn which completed after its lifecycle generation ended.
    """
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=timeout)
    except Exception:
        pass
    if proc.poll() is not None:
        _close_process_streams(proc)


def default_bin_path() -> str:
    return get_startup_context().speech_draft_bin or DEFAULT_BIN


class _Child:
    """One `speech-draft` process plus the state that belongs to IT alone.

    The per-child write queue is what makes double-buffering safe. Two children
    are briefly alive at a boundary, each with its own writer thread; on a
    single shared queue the OUTGOING child's writer would race the incoming
    one and swallow the next utterance's first frames.
    """

    __slots__ = ("proc", "locale", "queue", "cv", "queued_bytes", "retired",
                 "retired_at", "served", "ready")

    def __init__(self, proc, locale: str):
        self.proc = proc
        self.locale = locale
        self.queue: collections.deque[bytes | None] = collections.deque()
        self.cv = threading.Condition()
        self.queued_bytes = 0
        # True once its stdin has been asked to close: it is finalizing the
        # utterance that just ended and owes nothing about the next one.
        self.retired = False
        # When that happened, so an owner can bound how long it gets.
        self.retired_at = 0.0
        # Whether this child is or was the one SERVING audio, as opposed to a
        # standby that has only ever preheated. _emit_from gates `ready` on it.
        #
        # It defaults True and is turned OFF for a standby, rather than
        # defaulting False and being turned on, because _spawn_locked starts
        # the reader thread before its caller can label the child — so there is
        # a (microsecond, fork+exec-wide, never observed) window where a `ready`
        # is read before the label is applied. This orientation makes that
        # window forward a standby's `ready` once, which is a harmless extra
        # event; the other orientation made an ACTIVE child's `ready` vanish,
        # taking the session's first preheat with it.
        self.served = True
        # Set when the child actually announces that analyzer initialization
        # completed.  Standby ready events are intentionally not forwarded to
        # the caller, but retaining the state makes lifecycle coordination
        # observable without guessing an initialization delay.
        self.ready = False

    def retire(self) -> None:
        self.retired = True
        self.retired_at = time.monotonic()


class _WorkerHandle:
    """Join-compatible handle for a low-level, non-blocking thread launch.

    ``threading.Thread.start()`` waits without a deadline for the new thread's
    bootstrap acknowledgement.  That made both spawn and Stop vulnerable to a
    runtime scheduler stall.  ``_thread.start_new_thread`` returns after the OS
    accepts the launch; this explicit completion event preserves the bounded
    join contract Stop needs without another unbounded start handshake.
    """

    def __init__(self, child: _Child, target):
        self.child = child
        self.target = target
        self.started = threading.Event()
        self.done = threading.Event()
        self.ident: int | None = None

    def is_alive(self) -> bool:
        return not self.done.is_set()

    def join(self, timeout: float | None = None) -> None:
        self.done.wait(timeout)


class DraftASR:
    """Supervisor for the `speech-draft` children (one active, one preheated)."""

    def __init__(self, on_event, locale: str = "ko-KR", bin_path: str | None = None,
                 *, standby: bool = True):
        self.on_event = on_event
        self.locale = locale
        self.bin_path = bin_path or default_bin_path()
        self.available = os.path.isfile(self.bin_path)
        if not self.available:
            print(f"[draft-asr] helper not found at {self.bin_path} — "
                  "draft ASR unavailable", flush=True)
        self._active: _Child | None = None
        self._standby: _Child | None = None
        # Children that have been retired (stdin closing, finalizing their last
        # utterance) and have not exited yet. Without this list the outgoing
        # child at a warm boundary was reachable from nothing and could only
        # leave voluntarily -- see the module docstring's PROCESS BUDGET.
        self._retiring: list[_Child] = []
        # Independent ownership index for emergency shutdown.  The role slots
        # above are mutated under `_lock`; if a lifecycle operation wedges
        # while holding that lock, stop() still needs a way to find and kill
        # every process.  `_spawn_locked` publishes a child here immediately
        # after Popen returns and before it starts any worker thread.
        self._children: list[_Child] = []
        # Process ownership and lifecycle cancellation are deliberately
        # independent of `_lock`.  `_lock` protects role transitions, but a
        # spawn must release it while crossing the OS boundary so Stop can
        # cancel that generation.  This condition never covers Popen, worker
        # execution, stream close, or process waits.
        self._ownership = threading.Condition()
        self._generation = 0
        self._spawns_inflight = 0
        self._lock = threading.Lock()
        self._stopping = False
        self._restarts = 0
        self._threads: list[threading.Thread] = []
        self._planned_restarts = 0
        self._standby_enabled = standby
        self._standby_failures = 0
        self._standby_spawning = False

    # --------------------------------------------------- compatibility seams --
    # The active child's process/queue, under the names the rest of the tree
    # (and several focused unit tests) already know them by.

    @property
    def _proc(self) -> subprocess.Popen | None:
        if self._stopping:
            return None
        child = self._active
        return child.proc if child is not None else None

    @_proc.setter
    def _proc(self, proc) -> None:
        """Installing a bare process object makes it the active child, with no
        reader/writer threads. Production always goes through _spawn_locked;
        this exists for callers that hand-build a live process double."""
        child = _Child(proc, self.locale) if proc is not None else None
        self._active = child
        if child is not None:
            with self._ownership:
                self._children.append(child)

    @property
    def _write_q(self) -> collections.deque:
        child = self._active
        return child.queue if child is not None else collections.deque()

    @property
    def _queued_pcm_bytes(self) -> int:
        child = self._active
        return child.queued_bytes if child is not None else 0

    # ------------------------------------------------------------ lifecycle --

    def start(self):
        if not self.available:
            return
        with self._lock:
            if self._active is not None and self._active.proc.poll() is None:
                return  # already running
            with self._ownership:
                self._generation += 1
                self._stopping = False
            # No standby yet: it is preheated once the ACTIVE child reports
            # ready (see _emit_from). Booting two analyzers at once would make
            # them contend for exactly the resources the first one needs to
            # produce the session's first draft, and until the active child is
            # up there is no boundary to be ready for anyway.
            self._start_active_locked(self.locale)

    def _spawn_locked(self, locale: str | None = None):
        # Every caller spawns for the CURRENT sticky locale (finish_utterance
        # sets it from Whisper's verdict before spawning), so the argument is
        # optional; it stays explicit at the call sites because which locale a
        # child was born with is the crux of the standby-promotion decision.
        locale = locale or self.locale
        with self._ownership:
            if self._stopping:
                return _SPAWN_CANCELLED
            generation = self._generation
            self._spawns_inflight += 1

        # All callers hold `_lock`, but neither Popen nor worker creation may
        # sit behind Stop's role-state lock.  Release it across the complete OS
        # boundary; the generation check below prevents publication if Stop (or
        # a later start) wins while it is released.
        self._lock.release()
        proc = None
        child = None
        spawn_error = None
        cancelled = False
        try:
            try:
                # close_fds=False selects CPython's os.posix_spawn path on
                # POSIX for this absolute executable, eliminating fork/exec's
                # hidden-child error-pipe interval.  Windows already uses the
                # atomic CreateProcess handle-return path.
                proc = subprocess.Popen(
                    [self.bin_path, "--locale", locale],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, close_fds=False,
                )
                child = _Child(proc, locale)
            except Exception as exc:
                spawn_error = exc

            if child is not None:
                with self._ownership:
                    cancelled = (
                        self._stopping or generation != self._generation
                    )
                    if not cancelled:
                        # `_children` is an ownership registry, not a liveness
                        # cache.  In particular, a fast-exiting helper can be
                        # dead before its reader worker gets CPU.  Pruning it
                        # here made that worker fail the membership fence and
                        # exit without `_handle_exit`, abandoning all three
                        # Popen streams.  The reader removes its own child only
                        # after wait/close below; Stop clears the registry only
                        # after taking its own cleanup snapshot.
                        self._children.append(child)
                        self._threads = [
                            worker for worker in self._threads
                            if worker.is_alive()
                        ]
                        try:
                            for target in (
                                self._read_stdout,
                                self._read_stderr,
                                self._write_stdin,
                            ):
                                if not self._launch_worker_owned(
                                        child, generation, target):
                                    cancelled = True
                                    if child in self._children:
                                        self._children.remove(child)
                                    break
                        except Exception as exc:
                            spawn_error = exc
                            cancelled = True
                            if child in self._children:
                                self._children.remove(child)
        finally:
            if cancelled and proc is not None:
                _kill_reap_close(proc)
                child = None
            with self._ownership:
                self._spawns_inflight -= 1
                self._ownership.notify_all()
            self._lock.acquire()

        # Stop may have acquired `_lock`, cancelled this generation and
        # cleared the role slots while this spawn was waiting to reacquire it.
        # Revalidate after reacquisition so a killed child can never be
        # published into `_active` or `_standby` after Stop returned.
        if child is not None:
            with self._ownership:
                cancelled = (
                    self._stopping or generation != self._generation
                )
                if cancelled and child in self._children:
                    self._children.remove(child)
            if cancelled:
                _kill_reap_close(child.proc)
                child = None

        if spawn_error is not None:
            print(f"[draft-asr] spawn failed ({spawn_error})", flush=True)
            return None
        if cancelled:
            return _SPAWN_CANCELLED
        return child

    def _launch_worker_owned(self, child: _Child, generation: int,
                             target: Callable[[_Child], None]) -> bool:
        """Pre-register under ownership, launch outside it, then revalidate.

        A low-level thread start has no Python bootstrap wait, but it is still
        an OS boundary and therefore must not hold the condition Stop needs.
        If Stop wins while the launch is in flight, the wrapper observes the
        old generation and exits without touching the child.
        """
        if (self._stopping or generation != self._generation
                or child not in self._children):
            return False
        handle = _WorkerHandle(child, target)
        self._threads.append(handle)

        def finished():
            # The last retiree can finish after the final spawn. Release its
            # handle now, even when no later boundary will prune the list.
            with self._ownership:
                self._threads.remove(handle)
                handle.done.set()

        def run():
            try:
                with self._ownership:
                    valid = (
                        not self._stopping
                        and generation == self._generation
                        and child in self._children
                    )
                    if valid:
                        handle.started.set()
                if valid:
                    target(child)
            finally:
                finished()

        self._ownership.release()
        try:
            try:
                handle.ident = _thread.start_new_thread(run, ())
            except Exception:
                finished()
                raise
        finally:
            self._ownership.acquire()
        return not self._stopping and generation == self._generation

    def _start_active_locked(self, locale: str) -> bool:
        child = self._spawn_locked(locale)
        if child is _SPAWN_CANCELLED:
            return False
        if child is None:
            if self._stopping:
                # A concurrent stop can cancel an in-flight Popen after the
                # child was created.  That is lifecycle cancellation, not a
                # discovery that the helper is unavailable for later sessions.
                self._active = None
                return False
            print("[draft-asr] draft ASR unavailable", flush=True)
            self.available = False
            self._active = None
            return False
        child.served = True
        self._active = child
        return True

    def _preheat_locked(self):
        """Keep a warm child ready for the locale we expect at the next
        boundary (L-6). The sticky locale is the best predictor available: the
        speaker who just finished usually keeps the floor, and Whisper's
        language verdict for the utterance that just ended IS the next
        utterance's starting guess (see main.py's finish_utterance call)."""
        if (not self._standby_enabled or self._stopping or not self.available
                or self._standby_spawning):
            return
        self._sweep_retired_locked()
        standby = self._standby
        if standby is not None:
            if standby.proc.poll() is None:
                if standby.locale == self.locale:
                    return  # already warm for the right locale
                self._discard_standby_locked()
            else:
                # It is DEAD and we got here before its own reader thread did
                # (that thread spends up to 2 s in proc.wait before it can even
                # take this lock). Charging it here is the whole fix: this
                # branch used to just overwrite `_standby`, after which the
                # reader thread's _handle_exit matched neither `is _standby`
                # nor `is not _active`, charged nothing, and MAX_STANDBY_FAILURES
                # could be walked past forever by a standby that died on every
                # single spawn.
                self._standby = None
                self._charge_standby_failure_locked()
                if not self._standby_enabled:
                    return
        # _spawn_locked releases the role lock across Popen. Reserve this
        # slot so concurrent ready/exit observers cannot publish two standbys.
        self._standby_spawning = True
        try:
            child = self._spawn_locked(self.locale)
        finally:
            self._standby_spawning = False
        if child is _SPAWN_CANCELLED:
            return
        if child is None:
            if self._stopping:
                return
            # We could not hold a SECOND process. Same budget as a standby that
            # dies: one boundary's worth of warmth is the right price for a
            # transient fork failure under a spike, and the budget still
            # degrades to the cold path if it keeps happening.
            self._charge_standby_failure_locked()
            return
        # Label it BEFORE it is reachable as the standby. This is the only
        # child that is not serving audio, and _emit_from uses this to keep a
        # preheat announcement out of the caller's event stream.
        child.served = False
        self._standby = child
        # A crash budget or locale boundary may have changed while Popen
        # released the lock. Keep ownership, but discard obsolete preheating.
        if (not self.available or not self._standby_enabled
                or child.locale != self.locale):
            self._discard_standby_locked()

    def _charge_standby_failure_locked(self):
        """Count ONE lost standby, whoever notices it first.

        `_preheat_locked` and the dead child's own `_handle_exit` can both
        observe the same corpse. Before this existed, whichever arrived second
        found `_standby` already reassigned, matched neither identity check,
        and charged nothing — so the loser's observation was simply dropped and
        a standby that died on every spawn walked past its budget forever.

        Exactly-once needs no per-child flag. Of the three call sites, the two
        that charge an actual corpse — _handle_exit's standby branch and
        _preheat_locked's dead-standby branch — both clear `self._standby`
        BEFORE charging, and neither ever charges a child it did not just take
        out of that slot. So the second observer of the same corpse cannot
        reach this method at all: `_handle_exit` gates on
        `child is self._standby`, which the first observer has already made
        false. KEEP THAT ORDERING; it is the whole invariant. The third call
        site is a Popen that never produced a child, so there is nothing to
        double-count. (An earlier draft carried a `counted` flag as
        belt-and-braces. It was removed because no mutation could kill it —
        an untestable guard is a claim, not a protection.)

        A deliberate discard — wrong locale, shutdown — never arrives here at
        all: _discard_standby_locked clears the slot too, so the discarded
        child's _handle_exit fails the same identity check.
        """
        self._standby_failures += 1
        if self._standby_failures > MAX_STANDBY_FAILURES:
            self._standby_enabled = False
            print("[draft-asr] standby preheat failed "
                  f"{self._standby_failures}x — cold respawn at each boundary",
                  flush=True)

    def _discard_standby_locked(self):
        """Drop a standby we can no longer use (wrong locale, or shutting
        down). The slot is cleared BEFORE the kill, which is what makes its
        reader thread's _handle_exit read this as a deliberate discard rather
        than charge it as a preheat failure — the same ordering rule
        _charge_standby_failure_locked depends on."""
        child = self._standby
        if child is None:
            return
        self._standby = None
        child.retire()
        try:
            child.proc.kill()
        except Exception:
            pass
        # SIGKILL is not refusable, but the process is not gone until it is
        # reaped -- track it so resource_usage() counts it and stop() waits.
        self._retiring.append(child)

    # -------------------------------------------- ownership of retired kids --

    def _sweep_retired_locked(self):
        """Drop retirees that have exited; force out any left from an EARLIER
        boundary. This is what turns "one extra helper" into a bound.

        AT MOST ONE retiree may be waiting politely at a time. A retired child
        emits nothing — _emit_from discards its events, because main.py took
        that line down the instant it called finish_utterance — so the only
        thing its remaining lifetime buys is letting Apple's analyzer shut
        itself down instead of being killed. That is worth one boundary's
        grace and not two. Letting a second one accumulate is exactly how the
        live-helper count stopped being bounded: with a helper that ignores
        EOF and SIGTERM and a boundary every 0.6 s, per-child ladders alone
        still measured 3,4,5,6,7 live helpers, because each child's ladder was
        bounded but their overlap was not.

        So the newest retiree keeps its ladder (run by its own reaper thread —
        RETIRE_GRACE_SEC, then terminate, then kill) and everything older
        leaves now. RETIRE_HARD_SEC applies to the newest one here too, for a
        retiree whose reaper thread has somehow been outlived.

        This sweep is BOUNDARY-DRIVEN and there is no timer behind it, so it
        contributes nothing while a meeting is silent. What bounds a retiree
        then is _reap_retired's own thread; the two together are what make the
        helper count bounded in both regimes.

        Children stay in the list until poll() confirms they are gone, so
        resource_usage() keeps counting them and stop() still reaps them.
        """
        now = time.monotonic()
        alive = [c for c in self._retiring if c.proc.poll() is None]
        newest = max(alive, key=lambda c: c.retired_at, default=None)
        for child in alive:
            if child is newest and now - child.retired_at < RETIRE_HARD_SEC:
                continue
            print("[draft-asr] retired helper outstayed its exit window — "
                  "killing", flush=True)
            try:
                child.proc.kill()
            except Exception:
                pass
            with child.cv:
                child.cv.notify_all()
        self._retiring = alive

    def _start_reaper_locked(self, child: _Child):
        """Give one retired child a bounded exit, on a thread of its own.

        This rode on the child's WRITER thread at first, in a `finally` after
        it popped the sentinel — free, since that thread had nothing left to
        do. It is not reliable, and the case it misses is the one that needs it
        most: a writer parked inside `flush()` on a full pipe, because the
        helper stopped reading its stdin, never reaches its `finally` at all.
        The boundary sweep does not save it either — a meeting that goes quiet
        has no next boundary — so that child stayed alive indefinitely as a
        third helper. Measured before this moved: still alive at t+15 s with
        RETIRE_HARD_SEC at 6.0, `len(_retiring) == 1`, `live helpers == 3`.

        So it gets its own short-lived thread: one per utterance boundary,
        alive for at most RETIRE_GRACE_SEC plus the ladder (~4 s), and appended
        to `_threads` so stop()'s shared join budget already covers it.
        """
        with self._ownership:
            if self._stopping:
                return
            self._launch_worker_owned(
                child, self._generation, self._reap_retired
            )

    def _reap_retired(self, child: _Child):
        """Politeness first — Apple's finalizeAndFinishThroughEndOfInput needs
        a moment — then the terminate/kill ladder `stop()` always had.

        Stands down the instant `stop()` starts: from there the supervisor
        kills every child itself, and two threads racing the same ladder would
        only make Stop slower.
        """
        proc = child.proc
        deadline = time.monotonic() + RETIRE_GRACE_SEC
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return
            if self._stopping:
                return
            time.sleep(0.05)
        print("[draft-asr] retired helper did not exit on EOF — terminating",
              flush=True)
        try:
            proc.terminate()
            proc.wait(timeout=0.5)
            return
        except Exception:
            pass
        try:
            proc.kill()
            proc.wait(timeout=0.5)
        except Exception:
            pass

    def stop(self):
        """Bounded, idempotent shutdown. Worst case is a fixed ~6.1 s —
        STOP_LOCK_BUDGET_SEC to snapshot lifecycle state, at most
        STOP_SPAWN_BUDGET_SEC for an OS spawn already in flight,
        STOP_CHILD_LOCK_BUDGET_SEC to queue active-child EOF,
        2.5 s of polite-then-forced ladder for the ACTIVE child, plus
        STOP_REAP_BUDGET_SEC to reap everything already SIGKILLed, plus
        STOP_JOIN_BUDGET_SEC for every reader/writer thread TOGETHER.

        Every one of those is a wall-clock ceiling shared across children, not
        a per-item timeout, which is the point: `join(timeout=2)` over a thread
        list that grew by three per boundary turned Stop -- a button the user
        presses and waits on -- into a measured 26.1 s after six boundaries.
        The bound is now independent of how long the meeting ran.
        """
        # Cancel the generation under the ownership condition first.  No
        # process is ever published, and no worker is ever launched, without
        # passing through this condition with the same generation.  Popen runs
        # outside `_lock`, so Stop can always reach this cancellation point.
        with self._ownership:
            self._generation += 1
            self._stopping = True
            registered = list(self._children)
            self._children = []
            self._threads = [worker for worker in self._threads
                             if worker.is_alive()]
            threads = list(self._threads)

        # Role state remains protected by `_lock`.  On timeout do not mutate it
        # locklessly: the generation barrier already prevents its holder from
        # publishing a late spawn, `_proc` is hidden while stopping, and every
        # owned child above is still forced out.
        lock_acquired = self._lock.acquire(timeout=STOP_LOCK_BUDGET_SEC)
        active = None
        if lock_acquired:
            try:
                active = self._active
                self._active = None
                self._standby = None
                self._retiring = []
            finally:
                self._lock.release()
        if not lock_acquired:
            print("[draft-asr] lifecycle lock outstayed Stop budget — "
                  "forcing all helpers out", flush=True)

        # A caller may install a bare process through `_proc`; include the role
        # child when the lifecycle snapshot was available. Production children
        # are already present in `registered` before any worker can run.
        all_children: list[_Child] = []
        seen_children: set[int] = set()
        for child in ([active] + registered):
            if child is None or id(child) in seen_children:
                continue
            seen_children.add(id(child))
            all_children.append(child)

        graceful_active = active if lock_acquired else None
        # Everything except the active child owes the caller nothing. A standby
        # has never been fed a frame, so it has no `final` to produce; a retired
        # child's remaining output is already suppressed by _emit_from because
        # main.py took that line down when it called finish_utterance. Killing
        # both outright keeps Stop's budget where it was before double-buffering
        # instead of paying a polite EOF/terminate/kill ladder per process.
        doomed = [c for c in all_children if c is not graceful_active]
        for child in doomed:
            try:
                child.proc.kill()
            except Exception:
                pass
        if graceful_active is not None:
            # Writer-thread EOF asks SpeechAnalyzer to
            # finalizeAndFinishThroughEndOfInput. If that lifecycle call or a
            # blocked pipe does not exit promptly, the bounded fallback below
            # cancels the helper without ever stalling authoritative capture.
            active = graceful_active
            child_lock_acquired = active.cv.acquire(
                timeout=STOP_CHILD_LOCK_BUDGET_SEC)
            if child_lock_acquired:
                try:
                    active.queue.clear()
                    active.queued_bytes = 0
                    active.queue.append(None)
                    active.cv.notify_all()
                finally:
                    active.cv.release()
            else:
                # A stuck queue owner must not stand between the user and the
                # kill ladder.  Sacrifice the polite finalization attempt.
                try:
                    active.proc.kill()
                except Exception:
                    pass
            writer_handles = [
                worker for worker in threads
                if (getattr(worker, "child", None) is active
                    and getattr(getattr(worker, "target", None),
                                "__func__", None)
                    is DraftASR._write_stdin)
            ]
            if (child_lock_acquired
                    and not any(worker.started.is_set()
                                for worker in writer_handles)):
                # Generation cancellation can win before the pre-registered
                # writer executes its target. In that case no thread can own
                # the BufferedWriter lock, so closing here is both safe and
                # necessary to give a cooperative helper immediate EOF.
                _close_quietly(active.proc.stdin)
            proc = active.proc
            try:
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=0.5)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=0.5)
                    except Exception:
                        pass
        # Reap the SIGKILLs above under ONE shared budget. SIGKILL is not
        # refusable, so this is bookkeeping rather than waiting -- but it must
        # not become O(boundaries) either.
        reap_deadline = time.monotonic() + STOP_REAP_BUDGET_SEC
        for child in doomed:
            try:
                child.proc.wait(timeout=max(0.0,
                                            reap_deadline - time.monotonic()))
            except Exception:
                pass

        # A cancelled Popen finishes by killing/reaping/closing its own child
        # before decrementing this counter.  Wait under one shared finite
        # budget.  On POSIX close_fds=False uses os.posix_spawn, so a call still
        # inside the OS has not exposed an unregistered Popen child; when it
        # returns, the generation mismatch performs the mandatory cleanup.
        spawn_deadline = time.monotonic() + STOP_SPAWN_BUDGET_SEC
        with self._ownership:
            while self._spawns_inflight:
                remaining = spawn_deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._ownership.wait(remaining)

        join_deadline = time.monotonic() + STOP_JOIN_BUDGET_SEC
        for t in threads:
            remaining = join_deadline - time.monotonic()
            if remaining <= 0:
                break
            t.join(timeout=remaining)
        # Close synchronously only when every worker for that child is done.
        # This requires no cleanup Thread.start() and cannot contend with a
        # BufferedWriter lock. A worker that exceeded the shared join budget
        # retains responsibility for its own streams; Stop remains bounded.
        seen_processes: set[int] = set()
        for child in ([graceful_active] + doomed):
            if child is None or id(child.proc) in seen_processes:
                continue
            seen_processes.add(id(child.proc))
            proc = child.proc
            if proc.poll() is None:
                continue
            child_workers = [worker for worker in threads
                             if getattr(worker, "child", None) is child]
            if all(not worker.is_alive() for worker in child_workers):
                _close_process_streams(proc)

        # Stop's first ownership snapshot intentionally clears the registry so
        # concurrent lifecycle code cannot mistake a doomed child for a usable
        # one.  Cleanup is bounded, however, and a hostile/failed process
        # double can outlive every kill attempt.  Such a survivor must become
        # owned again before Stop returns: the stopped generation and cleared
        # roles prevent reuse, while `_children` keeps both the next Stop and
        # resource accounting authoritative.  Identity deduplication covers a
        # concurrent `_handle_exit` that retained the same still-live child.
        with self._ownership:
            for child in all_children:
                if (child.proc.poll() is None
                        and child not in self._children):
                    self._children.append(child)

    # ----------------------------------------------------------------- feed --

    def feed(self, chunk: np.ndarray | CanonicalPCM16, sample_offset: int):
        """Queue one frame without ever blocking capture.

        The helper writer owns a one-second latest-wins queue. Backpressure
        drops only draft audio and is emitted as a metric; authoritative PCM
        recording and Whisper input never share this queue.
        """
        if not self.available:
            return
        # Read the active child WITHOUT the supervisor lock (L-6): a single
        # attribute load is atomic in CPython, and finish_utterance/_preheat
        # hold that lock across Popen — blocking capture on it would put those
        # few milliseconds straight onto the audio path at every boundary.
        child = self._active
        if child is None:
            return
        proc = child.proc
        if proc.stdin is None or proc.poll() is not None:
            return
        if isinstance(chunk, CanonicalPCM16):
            pcm16 = chunk.bytes
        else:
            # Compatibility for non-production callers and focused unit tests.
            pcm = np.clip(np.asarray(chunk, dtype=np.float32), -1.0, 1.0)
            pcm16 = (pcm * 32767.0).astype(np.int16).tobytes()
        if len(pcm16) > MAX_QUEUED_PCM_BYTES:
            removed = len(pcm16) - MAX_QUEUED_PCM_BYTES
            pcm16 = pcm16[-MAX_QUEUED_PCM_BYTES:]
            sample_offset += removed // 2
            self._emit({"type": "draft_backpressure",
                        "dropped_ms": removed / 2 / SAMPLE_RATE * 1000})
        frame = (struct.pack("<I", len(pcm16))
                 + struct.pack("<Q", int(sample_offset)) + pcm16)
        dropped = 0
        with child.cv:
            while (child.queue
                   and child.queued_bytes + len(pcm16) > MAX_QUEUED_PCM_BYTES):
                if child.queue[0] is None:
                    # The head is the stdin SENTINEL -- the one item in this
                    # queue that is not audio, and the only thing that will
                    # ever close this child's stdin. Evicting it (which the
                    # latest-wins loop used to do silently) leaves a helper
                    # that never receives EOF, so it never finalizes and never
                    # exits: the same no-owner process leak the retirement
                    # ladder exists to prevent, reached from the backpressure
                    # path instead. Reachable on the COLD path, where the
                    # retired child stays `_active` and keeps being fed.
                    # Stop evicting; dropping newer draft audio is the whole
                    # point of this queue, and this child is finishing anyway.
                    break
                old = child.queue.popleft()
                old_pcm = max(0, len(old) - 12)
                child.queued_bytes -= old_pcm
                dropped += old_pcm
            child.queue.append(frame)
            child.queued_bytes += len(pcm16)
            child.cv.notify()
        if dropped:
            self._emit({"type": "draft_backpressure",
                        "dropped_ms": dropped / 2 / SAMPLE_RATE * 1000})

    def finish_utterance(self, next_locale: str | None = None):
        """Finalize the Apple analyzer and hand the next utterance a live one.

        The outgoing child is retired by queueing a sentinel that closes its
        stdin on ITS writer thread, so this lifecycle operation stays
        nonblocking to capture and to the event loop.

        L-6: the replacement is installed HERE rather than after the outgoing
        child has died. A warm standby for the right locale is promoted
        instantly (no dark window at all); otherwise a fresh child is spawned
        immediately, which still skips the outgoing child's finalize-and-exit
        wait. Only Popen itself runs on the caller's thread — measured at
        1.4-3.7 ms; the analyzer init that costs real time happens in the child.
        Either way the expected exit never consumes the crash budget.
        """
        if not self.available:
            return
        outgoing = None
        with self._lock:
            self._sweep_retired_locked()
            if next_locale:
                self.locale = next_locale
            child = self._active
            if child is None or child.proc.poll() is not None:
                return
            if child.retired:
                # Already retired and not yet replaced — only reachable on the
                # COLD path, where the outgoing child STAYS `_active` until it
                # exits. Retiring it twice queued a second sentinel and, worse,
                # incremented `_planned_restarts` a second time with only one
                # `_handle_exit` ever coming to decrement it. Each unit of that
                # drift buys a genuine crash a free restart later, because
                # _handle_exit spends the planned-restart branch before it ever
                # reaches the crash budget — so MAX_RESTARTS silently stops
                # meaning three. Measured: three cold boundaries 0.3 s apart
                # against a slow-finalizing helper drifted it 1 -> 2 -> 3.
                return
            child.retire()
            self._start_reaper_locked(child)
            outgoing = child
            promoted = None
            was_warm = False
            if self._standby_enabled:
                standby = self._standby
                if (standby is not None and standby.proc.poll() is None
                        and standby.locale == self.locale):
                    self._standby = None
                    promoted = standby
                    was_warm = True
                else:
                    # The locale flipped under the standby (a code-switch turn)
                    # or it died. Spawn for the new locale now rather than
                    # waiting for the outgoing child to exit first.
                    self._discard_standby_locked()
                    promoted = self._spawn_locked(self.locale)
                    if promoted is _SPAWN_CANCELLED:
                        return
            if promoted is not None:
                promoted.served = True
                self._active = promoted
                # The outgoing child has just stopped being reachable from
                # `_active`, and it is not the standby either. Without this
                # line it is owned by NOBODY: its only exit is voluntary
                # (sentinel -> stdin EOF -> the helper finalizes and exits),
                # and stop()'s terminate/kill ladder -- written for exactly the
                # case where that lifecycle call or a blocked pipe does NOT
                # exit promptly -- never sees it. Measured before this line
                # existed, against a helper that ignores EOF and SIGTERM: one
                # leaked process and three leaked threads per boundary, six
                # live helpers after six boundaries, stop() 26.3 s and all six
                # still running afterwards.
                self._retiring.append(outgoing)
                if was_warm:
                    # The promoted child announced ready during the LAST
                    # utterance, so no further ready is coming to trigger the
                    # next preheat — start it here. A cold promotion is left
                    # alone: its own ready will do it, without making it
                    # contend with a speculative sibling while it boots.
                    self._preheat_locked()
            else:
                # Cold path (standby disabled, or the spawn failed): the
                # outgoing child stays active and _handle_exit replaces it once
                # it has really exited — exactly the pre-L-6 behaviour.
                self._planned_restarts += 1
        with outgoing.cv:
            outgoing.queue.append(None)
            outgoing.cv.notify()

    def _write_stdin(self, child: _Child):
        proc = child.proc
        while True:
            with child.cv:
                while not child.queue and not self._stopping and proc.poll() is None:
                    child.cv.wait(timeout=0.5)
                if proc.poll() is not None:
                    return
                # Stop may become visible between its generation cancellation
                # and queueing the explicit sentinel. Treat stopping+empty as
                # that sentinel instead of returning with stdin still open.
                frame = child.queue.popleft() if child.queue else None
                if frame is not None:
                    child.queued_bytes = max(0, child.queued_bytes - (len(frame) - 12))
            if frame is None:
                try:
                    if proc.stdin:
                        proc.stdin.close()  # EOF => finalizeAndFinishThroughEndOfInput
                except Exception:
                    pass
                return
            try:
                if proc.stdin:
                    proc.stdin.write(frame)
                    proc.stdin.flush()
            except Exception:
                return

    # -------------------------------------------------------------- readers --

    def _read_stdout(self, child: _Child):
        try:
            for line in child.proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except Exception:
                    continue
                if isinstance(event, dict):
                    self._emit_from(child, event)
        except Exception:
            pass
        self._handle_exit(child)

    def _read_stderr(self, child: _Child):
        try:
            for line in child.proc.stderr:
                text = line.decode("utf-8", "replace").rstrip()
                if text:
                    print(f"[draft-asr] {text}", flush=True)
        except Exception:
            pass

    def _emit_from(self, child: _Child, event: dict):
        """Forward transcript events only from the live, non-retired child.

        2026-08-06 audit (L-6). A retired child still owes a `final` for the
        utterance that just ended, and main.py broadcasts `draft_retract` the
        instant it calls finish_utterance() — so that late final can only
        repaint a line the HUD has already taken down, now on top of the next
        speaker's drafts. It is dropped.

        `retired` is checked as well as identity because the two states come
        apart on the cold path: with no standby to promote, the outgoing child
        REMAINS `_active` until it has actually exited, so an identity-only
        gate would suppress the stale final when a standby happened to be
        available and forward it when one did not. Whether the HUD flickers
        must not depend on that.

        `ready` is a supervisor lifecycle signal rather than transcript text,
        so it keeps a LOOSER gate: any child that is or was the active one may
        announce itself, even after it has been retired, because that is the
        pre-L-6 contract and a late `ready` from a child that did serve audio
        is a true statement about a real spawn.

        What is dropped is a STANDBY's `ready` (`served` is False). That is an
        announcement from a process that has never been fed a frame and may
        never be, and forwarding it turned on_event's `ready` from "once per
        child the caller can hear from" into roughly one per utterance —
        an undocumented change to this module's contract, benign only because
        nothing in main.py keys off `ready` today. A contract that is safe only
        because no one reads it is not one to leave wrong. The standby stays
        observable to the supervisor through `_standby`, which is the only
        thing that ever needed it.

        The honest consequence, stated rather than hidden: on a WARM boundary
        the promoted child announced itself while it was still a standby and
        does not announce again, so the caller sees no `ready` for it. The
        contract is therefore "at most one `ready` per child that serves
        audio", not "exactly one" — a child can be promoted having already
        spoken. On the cold path it is unchanged: one per spawn, as before.

        `self._active` is read without the lock on purpose: it is a single
        attribute load (atomic in CPython), and taking the supervisor lock on
        the reader thread for every draft token would put lock traffic on the
        one path that has to stay cheap.
        """
        if event.get("type") == "ready":
            child.ready = True
            if not child.served:
                return  # a standby finished preheating: supervisor-internal
            # The active child is up and no longer needs the machine to itself:
            # warm the standby for the boundary that is now genuinely coming.
            if child is self._active and not child.retired:
                with self._lock:
                    self._preheat_locked()
        elif child.retired or child is not self._active:
            return
        self._emit(event)

    def _emit(self, event: dict):
        try:
            self.on_event(event)
        except Exception as e:
            print(f"[draft-asr] on_event error: {e}", flush=True)

    def _handle_exit(self, child: _Child):
        """Reader-thread EOF: a child exited. Restart the ACTIVE one
        (≤ MAX_RESTARTS crashes total) or degrade to unavailable and notify the
        caller. A standby's death is speculative work lost, not a fault of the
        draft tier, so it is budgeted separately.
        """
        try:
            child.proc.wait(timeout=CHILD_EXIT_GRACE_SEC)
        except Exception:
            pass
        if child.proc.poll() is None:
            # EOF without process exit used to restart the role while leaving
            # the old helper alive and role-invisible.  Each retry could add
            # another such orphan.  Force retirement under the same finite
            # kill/reap/close helper used for cancelled spawns.  If even kill
            # cannot make the process observable as dead, ownership is kept
            # below so Stop and resource accounting still see it.
            _kill_reap_close(child.proc)
        if child.proc.poll() is not None:
            # This path owns crashed/planned children that may already have
            # been replaced and therefore are no longer reachable by stop().
            # Release their parent-side Popen pipes here; otherwise every
            # restart leaks three descriptors until cyclic GC runs.
            _close_process_streams(child.proc)
            # A dead child leaves the ownership registry only after its
            # process is reaped and its parent-side streams are closed.  This
            # pairs with the no-pruning rule in `_spawn_locked`: scheduling
            # delay may postpone cleanup, but it can never turn a corpse into
            # an unowned resource.  If stdout reached EOF while the process is
            # still alive, keep ownership so Stop can force it out.
            with self._ownership:
                if child in self._children:
                    self._children.remove(child)
        with self._lock:
            # Untrack FIRST, unconditionally: a retired child that has actually
            # exited must leave `_retiring` whatever else this call decides,
            # including on the shutdown path below.
            if child in self._retiring:
                self._retiring.remove(child)
            if self._stopping:
                return
            if child is self._standby:
                self._standby = None
                self._charge_standby_failure_locked()
                if self._standby_enabled:
                    self._preheat_locked()
                return
            if child is not self._active:
                # Already replaced: promoted away at a boundary, or discarded.
                return
            unavailable_reason = None
            if child.proc.returncode == ASSETS_MISSING_EXIT:
                self.available = False
                self._active = None
                self._discard_standby_locked()
                crashed_out = True
                unavailable_reason = "assets_missing"
            elif self._planned_restarts:
                self._planned_restarts -= 1
                self._active = None
                # No preheat here either: the replacement's own ready triggers
                # it, once it is actually up.
                self._start_active_locked(self.locale)
                return
            elif self._restarts >= MAX_RESTARTS:
                self.available = False
                self._active = None
                self._discard_standby_locked()
                crashed_out = True
            else:
                self._restarts += 1
                restart_count = self._restarts
                self._active = None
                crashed_out = False
        if crashed_out:
            if unavailable_reason is None:
                print("[draft-asr] helper crashed too many times — draft ASR disabled",
                      flush=True)
                self._emit({"type": "draft_unavailable"})
            else:
                print("[draft-asr] speech assets missing — finals only", flush=True)
                self._emit({"type": "draft_unavailable", "reason": unavailable_reason})
            return
        with self._lock:
            if self._stopping:
                return  # stop() arrived before this restart ran
            if self._active is not None:
                # Someone else installed an active child while `_active` was
                # None -- a concurrent start(), or another restart. Spawning
                # here anyway would overwrite theirs and drop it into exactly
                # the owned-by-nobody state the retirement ladder exists to
                # prevent, except this one is not even retired so nothing would
                # ever close its stdin. Stand down; the crash budget this
                # restart already spent stands, which is correct -- the crash
                # happened.
                print("[draft-asr] restart superseded — a live child is "
                      "already active", flush=True)
                return
            print(f"[draft-asr] helper exited — restart "
                  f"{restart_count}/{MAX_RESTARTS}", flush=True)
            # No preheat here: the replacement's own ready triggers it, once it
            # is actually up (L-6).
            self._start_active_locked(self.locale)

    def resource_usage(self) -> dict | None:
        """CPU%/RSS(KB) of the live speech-draft children, or None if none run.

        R0.001: this is the one piece of the audit's "the one default path
        the arbiter can't see" gap this pass actually closes -- draft_asr
        has never reported its own resource use anywhere before this.
        Shells out to `ps` rather than adding a psutil dependency or a new
        native helper binary, matching this module's existing "small,
        dependency-free, subprocess-based" posture (see the module docstring
        for the same reasoning applied to the helper protocol itself).
        Read-only and best-effort: any failure (process gone, `ps` missing,
        unexpected output shape) returns None rather than raising, since a
        broken resource sample must never be allowed to affect captions.

        L-6: SUMMED over the active child, its warm standby, AND any child
        still retiring, with a `children` count so a reader can tell one helper
        from three. Reporting only the active one would tell the arbiter the
        draft tier costs a fraction of what it does -- and understating the
        cost is exactly the failure this method exists to prevent, in the
        release that introduced the second process.

        The retiring children were added when they were given an owner: while
        they were reachable from nothing they were also invisible here, so this
        method under-reported by exactly the leaked child. Two documented
        claims rested on that sum; both are now true again.
        """
        # `_children` is the authoritative ownership set.  Role slots omit a
        # helper between stdout EOF and confirmed cleanup, exactly when hiding
        # it would under-report a wedged process.  Snapshot under the ownership
        # condition and deduplicate defensively for compatibility-injected
        # children.
        with self._ownership:
            owned = list(self._children)
        procs = []
        seen = set()
        for child in owned:
            if id(child.proc) in seen:
                continue
            seen.add(id(child.proc))
            procs.append(child.proc)
        pids = [str(p.pid) for p in procs if p.poll() is None]
        if not pids:
            return None
        try:
            result = subprocess.run(
                ["ps", "-o", "%cpu=,rss=", "-p", ",".join(pids)],
                capture_output=True, text=True, timeout=1.0,
            )
        except Exception:
            return None
        if result.returncode != 0:
            return None
        cpu = rss = 0.0
        counted = 0
        for line in result.stdout.splitlines():
            parts = line.split()
            if len(parts) != 2:
                continue
            try:
                cpu += float(parts[0])
                rss += int(parts[1])
            except ValueError:
                return None
            counted += 1
        if not counted:
            return None
        return {"cpu_percent": cpu, "rss_kb": int(rss), "children": counted}
