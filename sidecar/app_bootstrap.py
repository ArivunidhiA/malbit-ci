"""Sidecar process startup and orphan handling."""
import asyncio
from collections.abc import Callable
import os
import sys
import threading
import time
from typing import NoReturn, Protocol


class _StartupServer(Protocol):
    async def start(self) -> None: ...


def _orphan_watchdog_loop(getppid, on_orphaned, sleep, poll_sec=5.0):
    """Poll until this process is orphaned (reparented to launchd/pid 1), then
    fire `on_orphaned` exactly once and return. Pure control flow with injected
    effects so tests can drive it without real processes or real time.

    Why this exists (2026-08-23): a sidecar started by a dev/QA shell on
    2026-08-20 outlived its shell by three days, kept LISTENing on the fixed
    WebSocket port, and every subsequent launch of the installed app found the
    port occupied, refused to spawn its own sidecar, and captured through the
    stale process instead — whose TCC identity was a long-dead terminal
    session, so system-audio capture was denied while System Settings showed
    Malbit as allowed. A sidecar whose parent has died has no supervisor, no
    app, and no user in front of it; holding the port only shadows the next
    real launch. Exiting is strictly safer than lingering."""
    while True:
        sleep(poll_sec)
        if getppid() == 1:
            on_orphaned()
            return


def _start_orphan_watchdog(shutdown_timeout: float):
    """Install the orphan watchdog on POSIX. On orphaning it sends SIGTERM
    to ourselves so the existing graceful
    shutdown path (_handle_shutdown_signal) flushes any active session first,
    with a hard os._exit backstop if that flush stalls past its own budget."""
    if os.name != "posix":
        return None
    import signal as _signal

    def _on_orphaned():
        print(
            "[sidecar] parent process is gone (reparented to launchd) — "
            "shutting down so a stale sidecar can never hold the WebSocket "
            "port and shadow a future app launch",
            flush=True,
        )
        try:
            os.kill(os.getpid(), _signal.SIGTERM)
        except OSError:
            os._exit(0)
        time.sleep(shutdown_timeout + 5.0)
        os._exit(0)

    thread = threading.Thread(
        target=_orphan_watchdog_loop,
        args=(os.getppid, _on_orphaned, time.sleep),
        name="orphan-watchdog",
        daemon=True,
    )
    thread.start()
    return thread


def run(server_factory: Callable[[], _StartupServer], *, shutdown_timeout: float) -> NoReturn:
    # 2026-07-26 (audit SEC-01): confidential meeting audio/transcripts were
    # inheriting the process umask (typically 0o022 -> 0o755 dirs/0o644
    # files, world-readable). Narrow it process-wide before any recording
    # directory or file is created; SessionRecorder.start()/
    # DurableSessionRecorder.start() additionally chmod the session dir
    # itself in case umask alone isn't enough (e.g. a pre-existing dir).
    os.umask(0o077)
    from platform_paths import application_data_root, sessions_root
    app_root = application_data_root()
    if os.environ.get("MALBIT_PRODUCTION") == "1":
        from export_policy import require_private_data_destination
        require_private_data_destination(app_root, app_data_root=app_root)
        require_private_data_destination(sessions_root(), app_data_root=app_root)
    if os.name == "posix":
        from platform_os import ensure_private_data_root
        ensure_private_data_root(app_root)
    # Fail-closed model integrity FIRST (P0-9/integrity, Jul 21 follow-up audit):
    # verify the bundled Silero/GTCRN/CAM++ .onnx against the SHA-256 hashes
    # pinned in integrity.KNOWN_MODELS (committed to source — the root of trust,
    # independent of any strippable checksums.json) before anything loads them. A
    # tampered/corrupted bundled model refuses to run; a merely-absent optional
    # model degrades unless launcher metadata selects the admitted ASR model.
    try:
        import integrity as _integrity

        _models_dir = os.path.join(os.path.dirname(__file__), "models")
        _integrity.verify_known_models(_models_dir)
    except RuntimeError as e:
        print(str(e), flush=True)
        print(
            "[sidecar] refusing to start with a compromised model bundle.", flush=True
        )
        sys.exit(2)
    except Exception as e:
        print(f"[integrity] startup verification skipped: {e}", flush=True)
    # Crash recovery and archive maintenance intentionally start only after
    # the WebSocket listener is live. ``SidecarServer.start`` exposes an honest
    # recovering state and keeps capture fenced until the crash-critical
    # cursor completes; non-critical projection/permission/retention work is
    # deferred and yields whenever capture is pending or active.
    # 2026-08-23: exit when our parent dies instead of squatting on the
    # WebSocket port forever (see _orphan_watchdog_loop for the incident).
    _start_orphan_watchdog(shutdown_timeout)
    server = server_factory()
    try:
        asyncio.run(server.start())
    except KeyboardInterrupt:
        # Fallback only: reached if SIGINT arrives before start() installs
        # its own graceful handler (_install_signal_handlers), or on a
        # platform where loop.add_signal_handler isn't supported at all —
        # the normal path is server.start() returning cleanly once
        # _handle_shutdown_signal resolves _shutdown_future.
        print("\n[sidecar] Shutting down...")
    print("[sidecar] Shutdown complete.", flush=True)
    sys.exit(0)
