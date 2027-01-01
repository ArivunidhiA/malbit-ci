"""Supervisor for the bundled native thermal/memory/power-state monitor."""
from __future__ import annotations

from startup_context import get_startup_context

import json
import os
import subprocess
import threading
import time


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BIN = os.path.join(_REPO_ROOT, "audiocap", "resource-monitor")
THERMAL_STATES = {"nominal", "fair", "serious", "critical", "unknown"}
PRESSURE_ALIASES = {
    "normal": "nominal",
    "nominal": "nominal",
    "warning": "fair",
    "fair": "fair",
    "serious": "serious",
    "critical": "critical",
    "unknown": "unknown",
}

# R0.005: the bundled macOS helper (audiocap/resource_monitor.m) emits exactly
# one sample per second, forever. A reading older than this is no longer
# evidence about the machine's CURRENT thermal/memory/power state, so it must
# stop being reported as if it were.
DEFAULT_STALE_SEC = 5.0
DEFAULT_MAX_RESTARTS = 5
DEFAULT_RESTART_BACKOFF_SEC = 1.0


def _close_process_streams(proc: subprocess.Popen) -> None:
    for stream in (proc.stdout, proc.stderr, proc.stdin):
        try:
            if stream is not None:
                stream.close()
        except Exception:
            pass


def _reap_process(proc: subprocess.Popen, *, timeout: float = 2.0) -> None:
    """Boundedly terminate/reap a helper and release parent-side pipes."""
    try:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=timeout)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=timeout)
        except Exception:
            pass
    _close_process_streams(proc)


def normalize_resource_sample(sample: dict) -> dict:
    """Normalize platform labels and preserve invalid sensor evidence.

    R0.005 — `monitor_valid`/`invalid_reason` keep their original union
    meaning ("was anything at all wrong with this sample"), but they are NOT a
    usable statement about the thermal/power/memory evidence, and measurement
    against the real bundled helper is what showed why: `audiocap/
    resource_monitor.m` puts ONLY process-tree-ownership accounting errors in
    its `invalid_reason` field (see `OwnedProcessSample`), and that accounting
    needs `resource-monitor --ownership-manifest`, which nothing in the shipped
    app ever sets — only `eval/tests/test_process_sample.py` does. So every
    single sample from a perfectly healthy sensor arrives carrying
    `invalid_reason: "ownership_manifest_missing"`, and `monitor_valid` is
    permanently False in production while thermal/pressure/power are entirely
    valid readings.

    `sensor_valid`/`sensor_invalid_reason` are therefore the signal that
    actually answers R0.005's question: are the thermal/power/memory labels in
    THIS sample real evidence? They cover exactly the labels normalized here
    plus an explicit `sensor_invalid_reason` supplied by the supervisor when
    there is no live helper at all (see `unknown_resource_sample`).
    """
    result = dict(sample)
    reasons = []
    sensor_reasons = []
    if result.get("invalid_reason"):
        reasons.append(str(result["invalid_reason"]))
    if result.get("sensor_invalid_reason"):
        reasons.append(str(result["sensor_invalid_reason"]))
        sensor_reasons.append(str(result["sensor_invalid_reason"]))
    thermal = result.get("thermal_state", "unknown")
    if thermal not in THERMAL_STATES:
        reasons.append("invalid_thermal_state")
        sensor_reasons.append("invalid_thermal_state")
        thermal = "unknown"
    pressure_raw = result.get("pressure_state", result.get("memory_pressure", "unknown"))
    pressure = PRESSURE_ALIASES.get(pressure_raw)
    if pressure is None:
        reasons.append("invalid_pressure_state")
        sensor_reasons.append("invalid_pressure_state")
        pressure = "unknown"
    power = result.get("power_source")
    if power not in {"ac", "battery", "unknown", None}:
        reasons.append("invalid_power_source")
        sensor_reasons.append("invalid_power_source")
        power = None
    result["thermal_state"] = thermal
    result["pressure_state"] = pressure
    result["memory_pressure"] = pressure
    result["power_source"] = power
    result["monitor_valid"] = not reasons
    result["invalid_reason"] = None if not reasons else ",".join(reasons)
    result["sensor_valid"] = not sensor_reasons
    result["sensor_invalid_reason"] = (
        None if not sensor_reasons else ",".join(sensor_reasons))
    return result


def unknown_resource_sample(reason: str) -> dict:
    """An explicit "there is currently no sensor evidence" sample (R0.005).

    The macOS adapter's acceptance criterion is that thermal/power/memory
    UNKNOWNS are explicit. Before this existed, the only unknowns the sidecar
    ever emitted came from a *running* helper that itself reported `unknown`;
    a helper that was never installed, failed to spawn, crashed mid-session or
    silently stopped emitting produced NO sample at all, so the last reading it
    ever managed to send stayed in `ResourceArbiter` (and in the broadcast
    metrics snapshot) forever. Silence is not the same as nominal, and this
    makes the difference a positive, observable fact instead of an absence.

    `thermal_state`/`pressure_state` are deliberately the honest `unknown`
    rather than a fabricated safe value. "Unknown" is only reported: it never
    makes the arbiter refuse, defer or cancel any job (2026-12-16 owner
    decision: everything always runs).
    """
    return normalize_resource_sample({
        "thermal_state": "unknown",
        "memory_pressure": "unknown",
        "power_source": "unknown",
        "thermal_measurement_available": False,
        "resource_monitor_available": False,
        "sensor_invalid_reason": reason,
    })


class ResourceMonitor:
    """Own the native helper's lifetime and the freshness of its readings.

    Three failure modes are reported as explicit unknowns rather than silence
    (R0.005): the helper binary is missing or unspawnable, the helper exits
    mid-session, and the helper is alive but has stopped emitting. The first
    two are also retried a bounded number of times, so a single crash degrades
    thermal management for seconds rather than for the whole app lifetime.
    """

    def __init__(self, on_sample, bin_path: str | None = None, *,
                 stale_sec: float | None = None,
                 max_restarts: int | None = None,
                 restart_backoff_sec: float | None = None):
        self.on_sample = on_sample
        self.bin_path = bin_path or get_startup_context().resource_monitor_bin or DEFAULT_BIN
        self.available = os.path.isfile(self.bin_path)
        self.stale_sec = (
            stale_sec if stale_sec is not None
            else DEFAULT_STALE_SEC)
        self.max_restarts = (
            max_restarts if max_restarts is not None
            else DEFAULT_MAX_RESTARTS)
        self.restart_backoff_sec = (
            restart_backoff_sec if restart_backoff_sec is not None
            else DEFAULT_RESTART_BACKOFF_SEC)
        self.restart_count = 0
        self._proc = None
        self._thread = None
        self._watchdog = None
        self._stopping = threading.Event()
        self._lock = threading.Lock()
        self._last_sample_at: float | None = None
        self._degraded_reason: str | None = None

    # -- reporting ---------------------------------------------------------

    def _deliver(self, sample: dict, *, fresh: bool) -> None:
        if fresh:
            from platform_os import available_memory_bytes
            sample = {**sample, "available_memory_bytes": available_memory_bytes()}
        if fresh:
            with self._lock:
                self._last_sample_at = time.monotonic()
                self._degraded_reason = None
        try:
            self.on_sample(sample)
        except Exception:
            # A failing consumer must never take down the supervisor: losing
            # the monitor is precisely the condition this class exists to
            # report, so it may not become a way to silence itself.
            pass

    def _report_unknown(self, reason: str) -> None:
        with self._lock:
            if self._degraded_reason == reason:
                return  # this exact condition is already outstanding
            self._degraded_reason = reason
        self._deliver(unknown_resource_sample(reason), fresh=False)

    @property
    def degraded_reason(self) -> str | None:
        """The outstanding "no sensor evidence" reason, or None when live."""
        with self._lock:
            return self._degraded_reason

    # -- lifecycle ---------------------------------------------------------

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stopping.clear()
        if not self.available:
            self._report_unknown("resource_monitor_binary_missing")
            return
        self.restart_count = 0
        self._thread = threading.Thread(target=self._supervise, daemon=True)
        self._thread.start()
        self._watchdog = threading.Thread(target=self._watch_freshness, daemon=True)
        self._watchdog.start()

    def _supervise(self):
        while not self._stopping.is_set():
            try:
                proc = subprocess.Popen([self.bin_path], stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True)
            except OSError:
                self.available = False
                self._report_unknown("resource_monitor_spawn_failed")
                return
            with self._lock:
                self._proc = proc
                # Start the freshness clock at spawn, so a helper that comes up
                # but never emits its first sample is detected too.
                self._last_sample_at = time.monotonic()
                self._degraded_reason = None
            self._read(proc)
            with self._lock:
                if self._proc is proc:
                    self._proc = None
            # Each crash/restart creates a fresh Popen.  Reap and close the old
            # instance before looping so a long session cannot leak zombies or
            # two pipe descriptors per helper restart.
            _reap_process(proc)
            if self._stopping.is_set():
                return
            self._report_unknown("resource_monitor_exited")
            self.restart_count += 1
            if self.restart_count > self.max_restarts:
                self._report_unknown("resource_monitor_restart_budget_exhausted")
                return
            if self._stopping.wait(timeout=max(0.0, self.restart_backoff_sec)):
                return

    def _read(self, proc):
        try:
            for line in proc.stdout:
                if self._stopping.is_set():
                    return
                try:
                    sample = json.loads(line)
                    if isinstance(sample, dict):
                        self._deliver(normalize_resource_sample(sample), fresh=True)
                    else:
                        self._deliver(normalize_resource_sample({
                            "thermal_state": "unknown",
                            "memory_pressure": "unknown",
                            "invalid_reason": "resource_sample_not_object",
                        }), fresh=True)
                except (json.JSONDecodeError, TypeError):
                    self._deliver(normalize_resource_sample({
                        "thermal_state": "unknown",
                        "pressure_state": "unknown",
                        "memory_pressure": "unknown",
                        "power_source": None,
                        "sensor_invalid_reason": "resource_sample_invalid_json",
                    }), fresh=True)
        except Exception:
            pass

    def _watch_freshness(self):
        interval = min(1.0, max(0.05, self.stale_sec / 4.0))
        while not self._stopping.wait(timeout=interval):
            with self._lock:
                last = self._last_sample_at
                degraded = self._degraded_reason is not None
            if degraded or last is None:
                continue
            if time.monotonic() - last > self.stale_sec:
                # Alive but silent (a wedged helper, a stopped process group,
                # a stalled pipe). Indistinguishable from dead as far as
                # evidence goes, and it must be reported as such.
                self._report_unknown("resource_monitor_stale")

    def stop(self):
        self._stopping.set()
        with self._lock:
            process, self._proc = self._proc, None
        if process is not None:
            _reap_process(process)
        for thread in (self._thread, self._watchdog):
            if thread is not None:
                thread.join(timeout=2)
        self._thread = None
        self._watchdog = None
