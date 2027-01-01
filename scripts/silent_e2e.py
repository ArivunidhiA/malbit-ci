#!/usr/bin/env python3
"""Cross-process Malbit smoke test that is incapable of starting audio.

This harness launches the real Python sidecar on an isolated loopback port and
drives only three protocol messages: ``auth``, ``chat_ask`` and ``shutdown``.
It also runs a Rust probe over the exact implementation behind the native
``list_sessions`` Tauri command.  It never launches the Tauri shell, invokes a
capture command, reads an audio artifact, or calls a playback program.

The committed fixture contains no audio and no utterances.  Consequently the
chat assertion is a useful fail-closed product check: the real cited-chat path
must return a terminal, grounded abstention without reaching any model.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any


SCHEMA = "malbit.silent-e2e.v1"
NATIVE_SCHEMA = "malbit.silent-e2e-native.v1"
FIXTURE_SESSION_ID = "silent-e2e-session-v1"
NATIVE_MARKER = "MALBIT_SILENT_E2E_NATIVE_RECEIPT="

# These are the only application messages this program may put on the wire.
# In particular, start/capture/audio/read-audio commands cannot be added by an
# innocent-looking call site without tripping _assert_silent_command.
SILENT_COMMAND_TYPES = frozenset({"auth", "chat_ask", "shutdown"})

# Executable basenames, not command-line substrings.  Looking at argv would
# flag this script's own safety documentation; looking at the executable name
# catches the actual native capture/playback helpers without false positives.
FORBIDDEN_PROCESS_BASENAMES = frozenset(
    {
        "mic-capture",
        "system-audio-capture",
        "malbit-audio-capture",
        "speech-draft",
        "screen-names",
        "afplay",
        "ffplay",
    }
)


class SilentE2EFailure(RuntimeError):
    pass


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _canonical_json(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_manifest(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise SilentE2EFailure(f"fixture contains a symbolic link: {path}")
        if path.is_file():
            rows.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "size": path.stat().st_size,
                    "sha256": _sha256_file(path),
                }
            )
    return rows


def _parse_process_table(output: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for raw in output.splitlines():
        fields = raw.strip().split(None, 1)
        if len(fields) != 2 or not fields[0].isdigit():
            continue
        basename = Path(fields[1].strip()).name
        if basename in FORBIDDEN_PROCESS_BASENAMES:
            found.append({"pid": int(fields[0]), "executable": basename})
    return found


def _forbidden_processes() -> list[dict[str, Any]]:
    if os.name == "nt":
        completed = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        rows = []
        for line in completed.stdout.splitlines():
            first = line.split(",", 1)[0].strip().strip('"')
            basename = Path(first).stem
            if basename in FORBIDDEN_PROCESS_BASENAMES:
                rows.append({"pid": None, "executable": basename})
        return rows
    completed = subprocess.run(
        ["ps", "-axo", "pid=,comm="],
        capture_output=True,
        text=True,
        timeout=3,
        check=True,
    )
    return _parse_process_table(completed.stdout)


class ProcessSentinel:
    def __init__(self, interval_seconds: float = 0.025):
        self.interval_seconds = interval_seconds
        self.samples = 0
        self.initial_snapshot: list[dict[str, Any]] | None = None
        self.final_snapshot: list[dict[str, Any]] | None = None
        self.first_detection: dict[str, Any] | None = None
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        present = _forbidden_processes()
        self.samples += 1
        self.initial_snapshot = present
        if present:
            raise SilentE2EFailure(
                "capture/playback helper already running; refusing silent E2E: "
                + json.dumps(present, sort_keys=True)
            )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                present = _forbidden_processes()
                self.samples += 1
                if present:
                    self.first_detection = {
                        "observed_at": _utc_now(),
                        "processes": present,
                    }
                    self._stop.set()
            except Exception as exc:  # fail closed if observation itself dies
                self.error = f"{type(exc).__name__}: {exc}"
                self._stop.set()

    def assert_clear(self) -> None:
        if self.error:
            raise SilentE2EFailure(f"process sentinel failed: {self.error}")
        if self.first_detection:
            raise SilentE2EFailure(
                "capture/playback helper appeared during silent E2E: "
                + json.dumps(self.first_detection, sort_keys=True)
            )

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self.final_snapshot = _forbidden_processes()
        self.samples += 1
        if self.final_snapshot and self.first_detection is None:
            self.first_detection = {
                "observed_at": _utc_now(),
                "processes": self.final_snapshot,
            }
        self.assert_clear()


def _assert_silent_command(message: dict[str, Any]) -> None:
    command_type = message.get("type")
    if command_type not in SILENT_COMMAND_TYPES:
        raise SilentE2EFailure(f"non-silent protocol command refused: {command_type!r}")


async def _send_json(websocket: Any, message: dict[str, Any]) -> None:
    _assert_silent_command(message)
    await websocket.send(json.dumps(message, separators=(",", ":")))


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


class OutputDrain:
    def __init__(self, stream: Any):
        self._stream = stream
        self._lines: list[str] = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        for line in self._stream:
            self._lines.append(line)

    def close(self) -> None:
        self._thread.join(timeout=2)

    @property
    def text(self) -> str:
        return "".join(self._lines)


def _run_native_probe(repo: Path, timeout_seconds: float) -> tuple[dict[str, Any], dict[str, Any]]:
    command = [
        "cargo",
        "test",
        "--manifest-path",
        str(repo / "src-tauri/Cargo.toml"),
        "silent_e2e_native_session_fixture_receipt",
        "--",
        "--nocapture",
    ]
    started = time.monotonic()
    completed = subprocess.run(
        command,
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
        env={**os.environ, "RUST_BACKTRACE": "0"},
    )
    output = completed.stdout + completed.stderr
    if completed.returncode != 0:
        raise SilentE2EFailure(
            f"native session probe failed ({completed.returncode}):\n{output[-4000:]}"
        )
    markers = [
        line.split(NATIVE_MARKER, 1)[1] for line in output.splitlines() if NATIVE_MARKER in line
    ]
    if len(markers) != 1:
        raise SilentE2EFailure("native session probe emitted no unique receipt marker")
    try:
        receipt = json.loads(markers[0])
    except json.JSONDecodeError as exc:
        raise SilentE2EFailure("native session probe emitted malformed JSON") from exc
    expected = {
        "schema": NATIVE_SCHEMA,
        "session_count": 1,
        "session_id": FIXTURE_SESSION_ID,
        "created_at": "2026-09-28T12:00:00Z",
        "mode": "meeting",
        "language": "auto",
        "has_transcript": True,
        "has_audio": False,
        "preview": "",
    }
    if receipt != expected:
        raise SilentE2EFailure(
            "native session enumeration receipt mismatch: " + json.dumps(receipt, sort_keys=True)
        )
    receipt["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
    binary_match = re.search(r"Running unittests src/lib\.rs \(([^)]+)\)", output)
    if binary_match is None:
        raise SilentE2EFailure("native probe did not identify its exact Rust test binary")
    binary = Path(binary_match.group(1))
    if not binary.is_absolute():
        binary = repo / binary
    if not binary.is_file():
        raise SilentE2EFailure("native probe Rust test binary is unavailable after execution")
    return receipt, {
        "output_sha256": _sha256_bytes(output.encode("utf-8")),
        "test_binary_sha256": _sha256_file(binary),
        "cargo_version": subprocess.run(
            ["cargo", "--version"], capture_output=True, text=True, timeout=3, check=True
        ).stdout.strip(),
        "rustc_version": subprocess.run(
            ["rustc", "--version"], capture_output=True, text=True, timeout=3, check=True
        ).stdout.strip(),
    }


async def _receive_json(websocket: Any, timeout: float) -> dict[str, Any]:
    raw = await asyncio.wait_for(websocket.recv(), timeout=timeout)
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise SilentE2EFailure("sidecar emitted a non-object WebSocket message")
    return value


async def _probe_sidecar(
    repo: Path,
    python: Path,
    session_root: Path,
    config_path: Path,
    timeout_seconds: float,
    sentinel: ProcessSentinel,
) -> tuple[dict[str, Any], str]:
    try:
        import websockets
        from websockets.exceptions import ConnectionClosed
    except ImportError as exc:
        raise SilentE2EFailure(
            "websockets is unavailable; run with sidecar/.venv312/bin/python"
        ) from exc

    port = _free_loopback_port()
    token = secrets.token_urlsafe(48)
    environment = dict(os.environ)
    for key in ("MALBIT_EXTRA_ORIGINS", "MALBIT_PRODUCTION", "MALBIT_RECORDINGS_DIR", "MALBIT_APPLICATION_SUPPORT_DIR"):
        environment.pop(key, None)
    environment.update(
        {
            "MALBIT_CONFIG_PATH": str(config_path),
            "MALBIT_STARTUP_CONTEXT": json.dumps({
                "translation_engine": "mock",
                "dual_capture": False,
                "transport": {
                    "ws_port": port,
                    "sidecar_token": token,
                    "recordings_dir": str(session_root),
                    "application_support_dir": str(config_path.parent),
                },
            }),
            "MALBIT_FORBID_REAL_MODELS": "1",
            "MALBIT_ALLOW_MODEL_DOWNLOAD": "0",
            "MALBIT_MEETING_MEMORY_CHAT": "0",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    launch_policy = {
        "authenticated": True,
        "loopback_only": True,
        "isolated_session_root": True,
        "real_models_forbidden": True,
        "network_model_download_forbidden": True,
        "capture_helper_paths_disabled": True,
        "meeting_dual_disabled": True,
    }
    process = subprocess.Popen(
        [str(python), str(repo / "sidecar/main.py")],
        cwd=repo,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert process.stdout is not None
    drain = OutputDrain(process.stdout)
    drain.start()
    started = time.monotonic()
    uri = f"ws://127.0.0.1:{port}"
    checks: dict[str, Any] = {
        "sidecar_pid": process.pid,
        "port": port,
        "token_sha256": _sha256_bytes(token.encode("utf-8")),
        "sent_command_types": [],
        "capture_helper_paths_disabled": True,
        "isolated_session_root": True,
        "config_sha256": _sha256_file(config_path),
        "launch_policy": launch_policy,
        "launch_policy_sha256": _sha256_bytes(_canonical_json(launch_policy)),
    }

    try:
        deadline = time.monotonic() + timeout_seconds
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            sentinel.assert_clear()
            if process.poll() is not None:
                raise SilentE2EFailure(
                    f"sidecar exited before accepting connections ({process.returncode})"
                )
            try:
                async with websockets.connect(
                    uri, origin="tauri://localhost", open_timeout=1
                ) as unauthorized:
                    message = {"type": "auth", "token": "wrong-token"}
                    _assert_silent_command(message)
                    checks["sent_command_types"].append("auth")
                    await unauthorized.send(json.dumps(message))
                    try:
                        await asyncio.wait_for(unauthorized.recv(), timeout=2)
                        raise SilentE2EFailure("wrong token received application data")
                    except ConnectionClosed as closed:
                        if closed.code != 4001:
                            raise SilentE2EFailure(
                                f"wrong token closed with {closed.code}, expected 4001"
                            )
                        checks["wrong_token_rejected"] = {
                            "close_code": closed.code,
                            "reason": closed.reason,
                        }
                break
            except (OSError, asyncio.TimeoutError) as exc:
                last_error = exc
                await asyncio.sleep(0.05)
        else:
            raise SilentE2EFailure(
                f"sidecar did not listen within {timeout_seconds}s: {last_error}"
            )

        remaining = max(1.0, deadline - time.monotonic())
        async with websockets.connect(
            uri, origin="tauri://localhost", open_timeout=min(3, remaining)
        ) as websocket:
            auth = {"type": "auth", "token": token}
            checks["sent_command_types"].append("auth")
            await _send_json(websocket, auth)

            status = await _receive_json(websocket, min(5, remaining))
            health = await _receive_json(websocket, min(5, remaining))
            if status.get("type") != "status":
                raise SilentE2EFailure(f"first authenticated message was not status: {status}")
            if status.get("recording") is not False or status.get("session_id") is not None:
                raise SilentE2EFailure(f"sidecar was not provably idle: {status}")
            if health.get("type") != "health" or set((health.get("components") or {}).keys()) != {
                "stt",
                "mt",
                "ollama",
            }:
                raise SilentE2EFailure(f"sidecar health shape mismatch: {health}")
            checks["authenticated_status"] = {
                "status": status.get("status"),
                "recording": status.get("recording"),
                "session_id": status.get("session_id"),
                "capture_ready": status.get("capture_ready"),
            }
            checks["health"] = {
                "components": health["components"],
                "detail": health.get("detail"),
            }

            request_id = "silent-e2e-chat-v1"
            chat = {
                "type": "chat_ask",
                "request_id": request_id,
                "question": "What decision was made?",
                "session_ids": [FIXTURE_SESSION_ID],
                "label": "silent E2E fixture",
                "recap": False,
            }
            checks["sent_command_types"].append("chat_ask")
            chat_started = time.monotonic()
            await _send_json(websocket, chat)
            terminal: dict[str, Any] | None = None
            progress: list[str] = []
            while time.monotonic() < deadline:
                sentinel.assert_clear()
                message = await _receive_json(
                    websocket, max(0.1, min(5, deadline - time.monotonic()))
                )
                if (
                    message.get("type") == "chat_progress"
                    and message.get("request_id") == request_id
                ):
                    progress.append(str(message.get("stage")))
                if message.get("request_id") == request_id and message.get("type") in {
                    "chat_answer",
                    "error",
                }:
                    terminal = message
                    break
            if terminal is None:
                raise SilentE2EFailure("chat did not emit a bounded terminal response")
            if terminal.get("type") != "chat_answer":
                raise SilentE2EFailure(f"chat terminal was an error: {terminal}")
            answer = terminal.get("answer") or {}
            if answer.get("abstained") is not True or answer.get("clauses") != []:
                raise SilentE2EFailure(f"empty-evidence chat did not abstain: {answer}")
            checks["chat_terminal"] = {
                "type": terminal["type"],
                "request_id": terminal.get("request_id"),
                "abstained": answer.get("abstained"),
                "abstain_reason": answer.get("abstain_reason"),
                "clause_count": len(answer.get("clauses") or []),
                "progress": progress,
                "elapsed_ms": round((time.monotonic() - chat_started) * 1000, 1),
            }

            shutdown = {"type": "shutdown", "deadline_ms": 5000}
            checks["sent_command_types"].append("shutdown")
            await _send_json(websocket, shutdown)
            while time.monotonic() < deadline:
                message = await _receive_json(
                    websocket, max(0.1, min(5, deadline - time.monotonic()))
                )
                if message.get("type") == "shutdown_ack":
                    if message.get("session_id") is not None:
                        raise SilentE2EFailure(
                            f"shutdown found an unexpected live session: {message}"
                        )
                    checks["shutdown_ack"] = {
                        "accepted": message.get("accepted"),
                        "session_id": message.get("session_id"),
                    }
                    break
            else:
                raise SilentE2EFailure("sidecar did not acknowledge shutdown")

        descendant_snapshot = _descendants_of(process.pid)
        await asyncio.to_thread(process.wait, 10)
        if process.returncode != 0:
            raise SilentE2EFailure(f"sidecar shutdown exit was {process.returncode}")
        lingering = [row for row in descendant_snapshot if _same_process_exists(row)]
        if lingering:
            raise SilentE2EFailure(
                "sidecar descendants survived shutdown: " + json.dumps(lingering)
            )
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            port_released = probe.connect_ex(("127.0.0.1", port)) != 0
        if not port_released:
            raise SilentE2EFailure("sidecar loopback port remained open after shutdown")
        expected_commands = ["auth", "auth", "chat_ask", "shutdown"]
        if checks["sent_command_types"] != expected_commands:
            raise SilentE2EFailure(
                f"wire command inventory changed: {checks['sent_command_types']}"
            )
        sentinel.assert_clear()
        checks["process_cleanup"] = {
            "sidecar_exit_code": process.returncode,
            "observed_descendants": descendant_snapshot,
            "lingering_descendants": lingering,
            "loopback_port_released": port_released,
        }
        checks["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
        return checks, _sha256_bytes(drain.text.encode("utf-8"))
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        drain.close()


def _source_hashes(repo: Path) -> dict[str, str]:
    paths = {
        "harness": repo / "scripts/silent_e2e.py",
        "sidecar": repo / "sidecar/main.py",
        "protocol": repo / "sidecar/protocol_handlers.py",
        "native_commands": repo / "src-tauri/src/commands.rs",
    }
    return {name: _sha256_file(path) for name, path in paths.items()}


def _process_rows() -> list[dict[str, Any]]:
    if os.name == "nt":
        return []
    completed = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,comm="],
        capture_output=True,
        text=True,
        timeout=3,
        check=True,
    )
    rows = []
    for raw in completed.stdout.splitlines():
        fields = raw.strip().split(None, 2)
        if len(fields) == 3 and fields[0].isdigit() and fields[1].isdigit():
            rows.append({"pid": int(fields[0]), "ppid": int(fields[1]), "comm": fields[2]})
    return rows


def _descendants_of(parent_pid: int) -> list[dict[str, Any]]:
    rows = _process_rows()
    selected: list[dict[str, Any]] = []
    frontier = {parent_pid}
    while frontier:
        children = [row for row in rows if row["ppid"] in frontier]
        if not children:
            break
        selected.extend(children)
        frontier = {row["pid"] for row in children}
    return selected


def _same_process_exists(expected: dict[str, Any]) -> bool:
    return any(
        row["pid"] == expected["pid"] and row["comm"] == expected["comm"] for row in _process_rows()
    )


def _source_fingerprint(repo: Path, python: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [str(python), str(repo / "scripts/source_fingerprint.py"), "--repo", str(repo)],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    value = json.loads(completed.stdout)
    if value.get("schema") != "malbit-source-fingerprint-v1":
        raise SilentE2EFailure("source fingerprint schema mismatch")
    return value


def _runtime_identity(path: Path) -> dict[str, Any]:
    invoked = path.absolute()
    target = path.resolve(strict=True)
    return {
        "invoked_path": str(invoked),
        "resolved_path": str(target),
        "sha256": _sha256_file(target),
    }


def _git_identity(repo: Path) -> dict[str, Any]:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repo,
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout
        )
        return {"commit": head, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _default_receipt(repo: Path) -> Path:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    # eval/results is intentionally excluded from the source fingerprint: a
    # receipt describes source, it must not recursively become source itself.
    return repo / "eval/results/silent-e2e" / f"receipt-{stamp}-{os.getpid()}.json"


def verify_receipt(value: dict[str, Any]) -> None:
    if value.get("schema") != SCHEMA or value.get("outcome") != "pass":
        raise SilentE2EFailure("receipt is not a passing silent E2E receipt")
    claimed = value.get("receipt_payload_sha256")
    unsigned = dict(value)
    unsigned.pop("receipt_payload_sha256", None)
    if claimed != _sha256_bytes(_canonical_json(unsigned)):
        raise SilentE2EFailure("receipt payload digest mismatch")
    checks = value.get("checks") or {}
    provenance = value.get("provenance") or {}
    source_before = provenance.get("source_fingerprint_before")
    source_after = provenance.get("source_fingerprint_after")
    source = provenance.get("source_fingerprint")
    if source_before is not None or source_after is not None:
        if source_before != source or source_after != source:
            raise SilentE2EFailure("receipt source changed during the silent E2E run")
    if checks.get("audio_files_in_fixture") != 0:
        raise SilentE2EFailure("receipt fixture contains audio")
    sidecar = checks.get("sidecar") or {}
    if sidecar.get("sent_command_types") != ["auth", "auth", "chat_ask", "shutdown"]:
        raise SilentE2EFailure("receipt command inventory is not silent")
    if (sidecar.get("authenticated_status") or {}).get("recording") is not False:
        raise SilentE2EFailure("receipt does not prove recording=false")
    if (sidecar.get("authenticated_status") or {}).get("session_id") is not None:
        raise SilentE2EFailure("receipt does not prove session_id=null")
    if (sidecar.get("chat_terminal") or {}).get("abstained") is not True:
        raise SilentE2EFailure("receipt does not prove a terminal abstention")
    if not re.fullmatch(r"[0-9a-f]{64}", str(sidecar.get("config_sha256") or "")):
        raise SilentE2EFailure("receipt does not bind the isolated config")
    launch_policy = sidecar.get("launch_policy") or {}
    if not launch_policy or not all(value is True for value in launch_policy.values()):
        raise SilentE2EFailure("receipt launch policy is not fail-closed")
    if sidecar.get("launch_policy_sha256") != _sha256_bytes(_canonical_json(launch_policy)):
        raise SilentE2EFailure("receipt launch policy digest mismatch")
    if (checks.get("native_session_enumeration") or {}).get("has_audio") is not False:
        raise SilentE2EFailure("native receipt did not prove a no-audio session")
    if (checks.get("process_sentinel") or {}).get("detections") != []:
        raise SilentE2EFailure("receipt records a forbidden process")
    cleanup = sidecar.get("process_cleanup") or {}
    if cleanup.get("sidecar_exit_code") != 0 or cleanup.get("loopback_port_released") is not True:
        raise SilentE2EFailure("receipt does not prove clean sidecar teardown")
    claims = value.get("claims") or {}
    for false_claim in (
        "packaged_app_e2e_closed",
        "webview_tauri_ipc_exercised",
        "real_model_inference_exercised",
        "native_dialogs_or_effects_exercised",
        "workflow_transaction_exercised",
    ):
        if claims.get(false_claim) is not False:
            raise SilentE2EFailure(f"receipt overclaims {false_claim}")


def _write_new(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as handle:
            handle.write(_canonical_json(value))
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        os.close(descriptor)


def run(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    repo = Path(__file__).resolve().parent.parent
    fixture = repo / "sidecar/tests/fixtures/silent_e2e_session"
    required = {"session.json", "transcript.txt", "utterances.jsonl"}
    present = {path.name for path in fixture.iterdir() if path.is_file()}
    if present != required:
        raise SilentE2EFailure(
            f"silent fixture inventory mismatch: expected {sorted(required)}, got {sorted(present)}"
        )
    audio_suffixes = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".pcm"}
    audio_files = [path for path in fixture.rglob("*") if path.suffix.lower() in audio_suffixes]
    if audio_files:
        raise SilentE2EFailure("silent fixture unexpectedly contains audio")

    receipt_path = Path(args.receipt).resolve() if args.receipt else _default_receipt(repo)
    started_at = _utc_now()
    started = time.monotonic()
    sentinel = ProcessSentinel()
    sentinel.start()
    try:
        python = Path(args.python).expanduser().absolute()
        if not python.is_file():
            raise SilentE2EFailure(f"Python interpreter is unavailable: {python}")
        source_before = _source_fingerprint(repo, python)
        if (
            args.expected_source_fingerprint
            and source_before.get("sha256") != args.expected_source_fingerprint
        ):
            raise SilentE2EFailure("source fingerprint does not match the requested candidate")
        native, native_runtime = _run_native_probe(repo, args.native_timeout)
        sentinel.assert_clear()
        with tempfile.TemporaryDirectory(prefix="malbit-silent-e2e-") as temporary:
            temp = Path(temporary)
            session_root = temp / "sessions"
            copied = session_root / FIXTURE_SESSION_ID
            shutil.copytree(fixture, copied)
            config_path = temp / "config.json"
            # Defense in depth for an accidental future native-shell launch:
            # every configurable capture helper resolves to a guaranteed-
            # absent path inside this disposable root.
            config_path.write_text(
                json.dumps({"MALBIT_NATIVE_HELPER_DIR": str(temp / "capture-disabled")}) + "\n",
                encoding="utf-8",
            )
            before = _tree_manifest(copied)
            content_before = {
                name: _sha256_file(copied / name) for name in ("transcript.txt", "utterances.jsonl")
            }
            sidecar, sidecar_log_sha256 = asyncio.run(
                _probe_sidecar(
                    repo,
                    python,
                    session_root,
                    config_path,
                    args.sidecar_timeout,
                    sentinel,
                )
            )
            content_after = {
                name: _sha256_file(copied / name) for name in ("transcript.txt", "utterances.jsonl")
            }
            if content_before != content_after:
                raise SilentE2EFailure("chat changed its transcript evidence fixture")
            after = _tree_manifest(copied)

        sentinel.close()
        temporary_root_removed = not temp.exists()
        if not temporary_root_removed:
            raise SilentE2EFailure("temporary session root survived cleanup")
        source_after = _source_fingerprint(repo, python)
        if source_after != source_before:
            raise SilentE2EFailure("source inputs changed during the silent E2E run")
        receipt: dict[str, Any] = {
            "schema": SCHEMA,
            "outcome": "pass",
            "started_at": started_at,
            "completed_at": _utc_now(),
            "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
            "bounds_seconds": {
                "native_probe": args.native_timeout,
                "sidecar_protocol": args.sidecar_timeout,
            },
            "provenance": {
                "git": _git_identity(repo),
                "python": sys.version.split()[0],
                "python_runtime": _runtime_identity(python),
                # Keep the original field for backwards-compatible consumers,
                # while the explicit endpoints prove there was no source race.
                "source_fingerprint": source_before,
                "source_fingerprint_before": source_before,
                "source_fingerprint_after": source_after,
                "source_sha256": _source_hashes(repo),
                "fixture_manifest": _tree_manifest(fixture),
                "native_runtime": native_runtime,
                "sidecar_log_sha256": sidecar_log_sha256,
            },
            "checks": {
                "audio_files_in_fixture": len(audio_files),
                "fixture_copy_before": before,
                "fixture_copy_after": after,
                "chat_evidence_content_unchanged": content_before == content_after,
                "native_session_enumeration": native,
                "sidecar": sidecar,
                "process_sentinel": {
                    "poll_interval_ms": sentinel.interval_seconds * 1000,
                    "samples": sentinel.samples,
                    "before": sentinel.initial_snapshot,
                    "during_forbidden_processes": [],
                    "during_clear_samples": max(0, sentinel.samples - 2),
                    "after": sentinel.final_snapshot,
                    "detections": [],
                },
                "temporary_session_root_removed": temporary_root_removed,
                "hardware_or_playback_invoked": False,
            },
            "boundaries": {
                "real": [
                    "sidecar subprocess",
                    "loopback WebSocket authentication and protocol",
                    "startup recovery and health publication",
                    "cited-chat handler, resource arbiter, retrieval, and terminal delivery",
                    "native list_sessions filesystem implementation",
                ],
                "deliberately_not_exercised": [
                    "microphone or system-audio capture",
                    "audio playback or audio artifact reads",
                    "ASR or translation model inference",
                    "WebView-to-Tauri IPC transport",
                    "operator meeting archive",
                ],
            },
            "claims": {
                "packaged_app_e2e_closed": False,
                "webview_tauri_ipc_exercised": False,
                "real_model_inference_exercised": False,
                "native_dialogs_or_effects_exercised": False,
                "workflow_transaction_exercised": False,
                "silent_sidecar_protocol_slice_passed": True,
                "native_session_enumeration_slice_passed": True,
            },
        }
        receipt["receipt_payload_sha256"] = _sha256_bytes(_canonical_json(receipt))
        verify_receipt(receipt)
        _write_new(receipt_path, receipt)
        return receipt_path, receipt
    finally:
        if sentinel._thread is not None and sentinel._thread.is_alive():
            sentinel.close()


def _parser() -> argparse.ArgumentParser:
    repo = Path(__file__).resolve().parent.parent
    default_python = repo / "sidecar/.venv312/bin/python"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", help="new JSON receipt path (never overwritten)")
    parser.add_argument(
        "--python",
        default=str(default_python if default_python.is_file() else Path(sys.executable)),
        help="Python interpreter used to launch the sidecar",
    )
    parser.add_argument("--native-timeout", type=float, default=180.0)
    parser.add_argument("--sidecar-timeout", type=float, default=30.0)
    parser.add_argument(
        "--expected-source-fingerprint",
        help="fail unless the complete source tree has this SHA-256 before and after",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.native_timeout <= 0 or args.sidecar_timeout <= 0:
        print("timeouts must be positive", file=sys.stderr)
        return 2
    try:
        path, receipt = run(args)
    except Exception as exc:
        repo = Path(__file__).resolve().parent.parent
        failed_path = Path(args.receipt).resolve() if args.receipt else _default_receipt(repo)
        failed: dict[str, Any] = {
            "schema": SCHEMA,
            "outcome": "fail",
            "completed_at": _utc_now(),
            "error": {"type": type(exc).__name__, "detail": str(exc)[:2000]},
            "claims": {
                "packaged_app_e2e_closed": False,
                "webview_tauri_ipc_exercised": False,
                "real_model_inference_exercised": False,
                "native_dialogs_or_effects_exercised": False,
                "workflow_transaction_exercised": False,
                "silent_sidecar_protocol_slice_passed": False,
                "native_session_enumeration_slice_passed": False,
            },
        }
        failed["receipt_payload_sha256"] = _sha256_bytes(_canonical_json(failed))
        try:
            _write_new(failed_path, failed)
            receipt_note = f"; receipt={failed_path}"
        except Exception as receipt_error:
            receipt_note = f"; failure receipt unavailable: {receipt_error}"
        print(
            f"[silent-e2e] FAIL: {type(exc).__name__}: {exc}{receipt_note}",
            file=sys.stderr,
        )
        return 1
    print(
        json.dumps(
            {
                "outcome": receipt["outcome"],
                "receipt": str(path),
                "receipt_payload_sha256": receipt["receipt_payload_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
