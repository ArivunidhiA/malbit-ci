"""Fail-closed, content-free socket observation for local calibration.

The observer samples Internet sockets owned by one process tree.  It does not
infer "no egress" from a missing command, an empty/error result, or insufficient
permissions: startup first creates a known loopback listener and requires the
selected OS backend to find it.

This is calibration evidence, not a packet-capture or physical-device
certification.  Short-lived connections between samples may require a
platform-native continuous observer in a later certification harness.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


CLASSIFIER_VERSION = 1


_RUNTIME_GUARD_INSTALLED = False


def require_local_model(model: str) -> None:
    """Reject Ollama hosted tags before dispatching any request."""
    _, separator, tag = model.strip().lower().rpartition(":")
    if ":cloud" in model.strip().lower() or separator and tag.endswith("-cloud"):
        raise ValueError("Hosted model requests are disabled")


def _require_loopback_address(address) -> None:
    if not isinstance(address, tuple) or len(address) < 2:
        raise PermissionError("Runtime networking requires an explicit loopback IP")
    try:
        local = ipaddress.ip_address(address[0]).is_loopback
    except ValueError:
        local = False
    if not local:
        raise PermissionError("Runtime networking requires an explicit loopback IP")


def _local_only_socket_audit(event: str, args: tuple) -> None:
    if event in {"socket.connect", "socket.sendto", "socket.bind"}:
        connection, address = args
        if connection.family != getattr(socket, "AF_UNIX", None):
            _require_loopback_address(address)
    elif event == "socket.getaddrinfo":
        host, port = args[:2]
        # localhost is resolved locally by the socket API. Other names could
        # send DNS traffic even when the eventual connect would be rejected.
        if host != "localhost":
            _require_loopback_address((host, port))
    elif event in {"socket.gethostbyname", "socket.gethostbyaddr"}:
        _require_loopback_address((args[0], 0))
    elif event == "socket.sendmsg":
        connection, address = args
        if connection.family != getattr(socket, "AF_UNIX", None) and address is not None:
            _require_loopback_address(address)


def install_local_only_runtime() -> None:
    """Install an irreversible Python socket guard before runtime imports.

    Native child containment remains the launcher's responsibility. This
    process-wide hook also covers socket aliases imported before installation.
    """
    global _RUNTIME_GUARD_INSTALLED
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["OLLAMA_NO_CLOUD"] = "1"
    if not _RUNTIME_GUARD_INSTALLED:
        sys.addaudithook(_local_only_socket_audit)
        _RUNTIME_GUARD_INSTALLED = True


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _endpoint_host(endpoint: str | None) -> str | None:
    if not endpoint:
        return None
    value = endpoint.strip()
    if value.startswith("["):
        closing = value.find("]")
        return value[1:closing] if closing >= 0 else None
    if ":" not in value:
        return value
    return value.rsplit(":", 1)[0]


def classify_socket(local_address: str | None, remote_address: str | None) -> str:
    """Classify an Internet socket without treating wildcard binds as local.

    A connected socket is loopback-only only when every named endpoint is a
    loopback IP.  A listener/UDP bind must itself be loopback.  Wildcard,
    unspecified, malformed, and non-IP addresses fail into ``non_loopback``.
    """
    endpoints = [value for value in (local_address, remote_address) if value]
    if not endpoints:
        return "non_loopback"
    for endpoint in endpoints:
        host = _endpoint_host(endpoint)
        if not host or host == "*":
            return "non_loopback"
        try:
            address = ipaddress.ip_address(host.split("%", 1)[0])
        except ValueError:
            return "non_loopback"
        if not address.is_loopback:
            return "non_loopback"
    return "loopback"


def parse_lsof_fields(output: str) -> list[dict[str, Any]]:
    """Parse ``lsof -F pcfPnT`` records into content-free socket metadata."""
    sockets: list[dict[str, Any]] = []
    pid: int | None = None
    command = ""
    current: dict[str, Any] | None = None

    def finish() -> None:
        nonlocal current
        if current is None or not current.get("protocol") or not current.get("name"):
            current = None
            return
        name = str(current.pop("name"))
        local, separator, remote = name.partition("->")
        current["local_address"] = local or None
        current["remote_address"] = remote if separator else None
        current["classification"] = classify_socket(
            current["local_address"], current["remote_address"])
        sockets.append(current)
        current = None

    for raw_line in output.splitlines():
        if not raw_line:
            continue
        field, value = raw_line[0], raw_line[1:]
        if field == "p":
            finish()
            try:
                pid = int(value)
            except ValueError:
                pid = None
        elif field == "c":
            command = value
        elif field == "f":
            finish()
            current = {"pid": pid, "command": command, "fd": value}
        elif field == "P" and current is not None:
            current["protocol"] = value.lower()
        elif field == "n" and current is not None:
            current["name"] = value
        elif field == "T" and current is not None and value.startswith("ST="):
            current["state"] = value[3:]
    finish()
    return sockets


def _process_tree_from_ps(output: str, root_pid: int) -> set[int]:
    children: dict[int, set[int]] = {}
    visible: set[int] = set()
    for line in output.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            pid, parent = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        visible.add(pid)
        children.setdefault(parent, set()).add(pid)
    if root_pid not in visible:
        raise RuntimeError(f"root process {root_pid} is not visible to process observer")
    owned = {root_pid}
    pending = [root_pid]
    while pending:
        for child in children.get(pending.pop(), ()):
            if child not in owned:
                owned.add(child)
                pending.append(child)
    return owned


class ConnectionObserver:
    """Sample sockets for ``root_pid`` and descendants on macOS/Linux/Windows."""

    def __init__(
        self, root_pid: int | None = None, *, sample_interval_s: float = 0.1,
        platform: str | None = None,
        run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.root_pid = root_pid or os.getpid()
        self.sample_interval_s = max(0.02, sample_interval_s)
        self.platform = platform or sys.platform
        self._run = run
        self._tool_paths: dict[str, str] = {}
        self._started_at: str | None = None
        self._started_monotonic: float | None = None
        self._stopped_at: str | None = None
        self._samples = 0
        self._pids_seen: set[int] = set()
        self._sockets: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._errors: list[str] = []
        self._preflight_passed = False
        self._stop = threading.Event()
        self._sample_condition = threading.Condition()
        self._thread: threading.Thread | None = None

    def _resolve_tools(self) -> None:
        if self.platform == "win32":
            powershell = shutil.which("powershell.exe") or shutil.which("pwsh")
            if not powershell:
                raise RuntimeError("PowerShell connection tooling is unavailable")
            self._tool_paths = {"powershell": str(Path(powershell).resolve())}
            return
        if self.platform.startswith(("darwin", "linux")):
            lsof = shutil.which("lsof")
            ps = shutil.which("ps")
            if not lsof or not ps:
                missing = "lsof" if not lsof else "ps"
                raise RuntimeError(f"required connection tool {missing!r} is unavailable")
            self._tool_paths = {
                "lsof": str(Path(lsof).resolve()),
                "ps": str(Path(ps).resolve()),
            }
            return
        raise RuntimeError(f"unsupported connection-observer platform {self.platform!r}")

    def _snapshot_posix(self) -> tuple[set[int], list[dict[str, Any]]]:
        process_result = self._run(
            [self._tool_paths["ps"], "-axo", "pid=,ppid="],
            capture_output=True, text=True, timeout=5,
        )
        if process_result.returncode != 0:
            raise RuntimeError(
                f"process-tree tool failed ({process_result.returncode}): "
                f"{process_result.stderr.strip()[:200]}")
        pids = _process_tree_from_ps(process_result.stdout, self.root_pid)
        socket_result = self._run(
            [self._tool_paths["lsof"], "-nP", "-a", "-p",
             ",".join(str(pid) for pid in sorted(pids)), "-i", "-F", "pcfPnT"],
            capture_output=True, text=True, timeout=10,
        )
        denied = socket_result.stderr.strip()
        if socket_result.returncode not in (0, 1):
            raise RuntimeError(
                f"connection tool failed ({socket_result.returncode}): {denied[:200]}")
        if denied and any(marker in denied.lower() for marker in (
                "permission denied", "not permitted", "can't stat", "cannot stat")):
            raise RuntimeError(f"connection tool lacks coverage: {denied[:200]}")
        sockets = parse_lsof_fields(socket_result.stdout)
        return pids, sockets

    @staticmethod
    def _powershell_script(root_pid: int) -> str:
        return rf"""
$ErrorActionPreference = 'Stop'
$rootPid = {root_pid}
$all = @(Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId)
$owned = [System.Collections.Generic.HashSet[int]]::new()
[void]$owned.Add([int]$rootPid)
do {{
  $changed = $false
  foreach ($proc in $all) {{
    if ($owned.Contains([int]$proc.ParentProcessId) -and
        $owned.Add([int]$proc.ProcessId)) {{ $changed = $true }}
  }}
}} while ($changed)
$rows = @()
foreach ($conn in @(Get-NetTCPConnection -ErrorAction Stop)) {{
  if ($owned.Contains([int]$conn.OwningProcess)) {{
    $rows += [pscustomobject]@{{
      pid=[int]$conn.OwningProcess; protocol='tcp'; state=[string]$conn.State;
      local_address=('[{{0}}]:{{1}}' -f $conn.LocalAddress,$conn.LocalPort);
      remote_address=$(if ([int]$conn.RemotePort -gt 0) {{
        ('[{{0}}]:{{1}}' -f $conn.RemoteAddress,$conn.RemotePort)
      }} else {{ $null }})
    }}
  }}
}}
foreach ($conn in @(Get-NetUDPEndpoint -ErrorAction Stop)) {{
  if ($owned.Contains([int]$conn.OwningProcess)) {{
    $rows += [pscustomobject]@{{
      pid=[int]$conn.OwningProcess; protocol='udp'; state=$null;
      local_address=('[{{0}}]:{{1}}' -f $conn.LocalAddress,$conn.LocalPort);
      remote_address=$null
    }}
  }}
}}
[pscustomobject]@{{pids=@($owned);sockets=$rows}} | ConvertTo-Json -Compress -Depth 5
"""

    def _snapshot_windows(self) -> tuple[set[int], list[dict[str, Any]]]:
        result = self._run(
            [self._tool_paths["powershell"], "-NoProfile", "-NonInteractive",
             "-Command", self._powershell_script(self.root_pid)],
            capture_output=True, text=True, timeout=15,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"PowerShell connection observer failed ({result.returncode}): "
                f"{result.stderr.strip()[:200]}")
        try:
            payload = json.loads(result.stdout)
            pids = {int(pid) for pid in payload["pids"]}
            rows = payload["sockets"]
            if not isinstance(rows, list):
                rows = [rows]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError("PowerShell connection observer returned invalid data") from exc
        if self.root_pid not in pids:
            raise RuntimeError(f"root process {self.root_pid} is not visible to PowerShell")
        sockets = []
        for row in rows:
            if not isinstance(row, dict):
                raise RuntimeError("PowerShell connection observer returned an invalid socket")
            item = {
                "pid": int(row["pid"]),
                "protocol": str(row["protocol"]).lower(),
                "state": row.get("state"),
                "local_address": row.get("local_address"),
                "remote_address": row.get("remote_address"),
            }
            item["classification"] = classify_socket(
                item["local_address"], item["remote_address"])
            sockets.append(item)
        return pids, sockets

    def _snapshot(self) -> tuple[set[int], list[dict[str, Any]]]:
        if self.platform == "win32":
            return self._snapshot_windows()
        return self._snapshot_posix()

    def _preflight(self) -> None:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.bind(("127.0.0.1", 0))
            probe.listen(1)
            port = probe.getsockname()[1]
            pids, sockets = self._snapshot()
            if not any(
                row.get("pid") == self.root_pid
                and row.get("local_address") in {
                    f"127.0.0.1:{port}", f"[127.0.0.1]:{port}"}
                and row.get("classification") == "loopback"
                for row in sockets
            ):
                raise RuntimeError(
                    "connection observer could not see its known loopback probe; "
                    "permissions or tooling coverage are insufficient")
            self._pids_seen.update(pids)
            self._preflight_passed = True
        finally:
            probe.close()

    def _record_once(self) -> None:
        pids, sockets = self._snapshot()
        with self._sample_condition:
            self._pids_seen.update(pids)
            for row in sockets:
                key = (
                    row.get("pid"), row.get("protocol"), row.get("state"),
                    row.get("local_address"), row.get("remote_address"),
                )
                self._sockets[key] = row
            self._samples += 1
            self._sample_condition.notify_all()

    @property
    def sample_count(self) -> int:
        with self._sample_condition:
            return self._samples

    def wait_for_sample_count(self, minimum: int, timeout: float) -> bool:
        """Wait until a completed socket-table sample reaches ``minimum``.

        Calibration and integration tests use this observable predicate rather
        than guessing how many polling intervals a particular machine needs.
        """
        with self._sample_condition:
            return self._sample_condition.wait_for(
                lambda: self._samples >= max(0, int(minimum)),
                timeout=max(0.0, float(timeout)),
            )

    def _sample_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._record_once()
            except Exception as exc:
                self._errors.append(str(exc))
                self._stop.set()
                return
            self._stop.wait(self.sample_interval_s)

    def start(self) -> None:
        self._started_at = _utc_now()
        self._started_monotonic = time.monotonic()
        try:
            self._resolve_tools()
            self._preflight()
            self._thread = threading.Thread(
                target=self._sample_loop, name="calibration-network-observer", daemon=True)
            self._thread.start()
        except Exception as exc:
            self._errors.append(str(exc))

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.sample_interval_s * 4))
            if self._thread.is_alive():
                self._errors.append("connection observer thread did not stop")
        self._stopped_at = _utc_now()
        elapsed = (
            max(0.0, time.monotonic() - self._started_monotonic)
            if self._started_monotonic is not None else 0.0
        )
        rows = list(self._sockets.values())
        loopback = [row for row in rows if row.get("classification") == "loopback"]
        non_loopback = [
            row for row in rows if row.get("classification") == "non_loopback"]
        tool_provenance: dict[str, dict[str, str]] = {}
        for name, path in self._tool_paths.items():
            entry = {"path": path}
            try:
                entry["sha256"] = _sha256_file(path)
            except OSError as exc:
                self._errors.append(f"cannot hash observer tool {path}: {exc}")
            tool_provenance[name] = entry
        implementation_path = str(Path(__file__).resolve())
        observer_provenance = {"path": implementation_path}
        try:
            observer_provenance["sha256"] = _sha256_file(implementation_path)
        except OSError as exc:
            self._errors.append(
                f"cannot hash connection observer implementation {implementation_path}: {exc}")
        valid = bool(
            self._preflight_passed and self._samples > 0 and not self._errors
            and tool_provenance
            and all(len(item.get("sha256", "")) == 64
                    for item in tool_provenance.values())
            and len(observer_provenance.get("sha256", "")) == 64
        )
        return {
            "schema_version": 1,
            "status": "valid" if valid else "invalid",
            "platform": self.platform,
            "root_pid": self.root_pid,
            "scope": "root_process_and_descendants",
            "method": "socket_table_polling",
            "classifier_version": CLASSIFIER_VERSION,
            "started_at": self._started_at,
            "stopped_at": self._stopped_at,
            "duration_seconds": round(elapsed, 6),
            "sample_interval_seconds": self.sample_interval_s,
            "sample_count": self._samples,
            "pids_observed": sorted(self._pids_seen),
            "preflight_loopback_probe_passed": self._preflight_passed,
            "observer_provenance": observer_provenance,
            "tool_provenance": tool_provenance,
            "loopback_socket_count": len(loopback),
            "non_loopback_socket_count": len(non_loopback),
            "loopback_sockets": loopback,
            "non_loopback_sockets": non_loopback,
            "errors": list(self._errors),
        }
