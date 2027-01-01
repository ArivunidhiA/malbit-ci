#!/usr/bin/env python3
"""Bind development evidence to one exact Malbit source-tree candidate.

This tool deliberately does not turn a dirty checkout into a release.  It makes
the weaker, useful claim auditable: a candidate identity, test receipt, silent
E2E receipt, and install metadata all name the same complete source fingerprint.
Outputs belong under ``eval/results`` (excluded from source fingerprinting).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import signal
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.silent_e2e import verify_receipt as verify_silent_receipt
from scripts.source_fingerprint import fingerprint


CANDIDATE_SCHEMA = "malbit.candidate-identity.v1"
TEST_SCHEMA = "malbit.candidate-test-receipt.v5"
BINDING_SCHEMA = "malbit.candidate-evidence-binding.v3"
EXECUTABLE_PROVENANCE_SCHEMA = "malbit.executable-provenance.v1"
EXECUTION_PROGRESS_SCHEMA = "malbit.candidate-test-progress.v1"
MODULE_REPO_ROOT = Path(__file__).resolve().parent.parent

CANDIDATE_FIELDS = frozenset(
    {
        "schema",
        "created_at",
        "source_fingerprint",
        "git_commit",
        "git_dirty",
        "candidate_class",
        "release_eligible",
        "candidate_id",
        "limitations",
        "payload_sha256",
    }
)
SOURCE_FINGERPRINT_FIELDS = frozenset({"schema", "sha256", "file_count", "byte_count"})
TEST_RECEIPT_FIELDS = frozenset(
    {
        "schema",
        "outcome",
        "started_at",
        "completed_at",
        "candidate_id",
        "role",
        "controlled_environment",
        "execution_policy",
        "timed_out",
        "launch_error",
        "runner_error",
        "evidence_failure_phase",
        "execution_cleanup",
        "execution_timing",
        "source_observation",
        "source_fingerprint_before",
        "source_fingerprint_after",
        "command",
        "executable_provenance",
        "working_directory",
        "exit_code",
        "log",
        "progress",
        "claims",
        "payload_sha256",
    }
)
PROGRESS_FIELDS = frozenset(
    {
        "schema",
        "candidate_id",
        "role",
        "status",
        "started_at",
        "updated_at",
        "heartbeat_count",
        "child_pid",
        "timed_out",
        "exit_code",
        "cleanup",
        "timing",
    }
)
EXECUTION_TIMING_FIELDS = frozenset(
    {
        "launch_elapsed_seconds",
        "total_elapsed_seconds",
        "deadline_started_before_launch",
        "launch_call_cancellable",
    }
)
TEST_LOG_FIELDS = frozenset({"name", "sha256", "byte_count"})
BINDING_FIELDS = frozenset(
    {
        "schema",
        "created_at",
        "candidate",
        "install_provenance",
        "silent_receipts",
        "test_receipts",
        "conclusions",
        "limitations",
        "payload_sha256",
    }
)
INSTALL_PROVENANCE_COMMON_FIELDS = frozenset(
    {
        "schema_version",
        "install_mode",
        "immutable_runtime",
        "source_commit",
        "source_fingerprint_schema",
        "source_fingerprint_sha256",
        "source_fingerprint_file_count",
        "source_fingerprint_byte_count",
        "installed_by",
        "note",
    }
)
PRODUCTION_INSTALL_PROVENANCE_FIELDS = frozenset(
    {
        "install_receipt_schema",
        "app_tree_inventory_schema_version",
        "app_tree_inventory_sha256",
        "app_tree_artifact_count",
        "app_tree_total_bytes",
        "signer_identity",
        "signer_designated_requirement",
        "signer_team_identifier",
        "headless_build_identity_sha256",
    }
)

# These are fail-closed wall-clock ceilings, not performance targets.  They are
# deliberately several times slower than the measured local suites so a busy
# CI host can finish. The deadline starts before Popen and includes launch
# elapsed time, but Python's Popen call itself is not cancellable; that narrow
# OS-launch boundary is stated in every candidate's limitations. Keep the exact
# values in receipts: changing a bound is an audited evidence-policy change.
ROLE_TIMEOUT_SECONDS = {
    "python_collection_partition": 15 * 60,
    "python_correctness_coverage": 2 * 60 * 60,
    "python_silver_coverage": 60 * 60,
    "python_performance": 30 * 60,
    "frontend_unit": 30 * 60,
    "frontend_build": 30 * 60,
    "rust_default": 60 * 60,
    "rust_development": 60 * 60,
    "supplemental": 60 * 60,
}
HEARTBEAT_INTERVAL_SECONDS = 15.0
TERMINATION_GRACE_SECONDS = 5.0

# Core evidence never resolves these names through the caller's PATH.  The
# ordered locations are deliberately narrow and must be reviewed when a new
# supported toolchain location is introduced.
TRUSTED_EXECUTABLE_CANDIDATES = {
    "sh": (Path("/bin/sh"),),
    "pnpm": (
        Path("/opt/homebrew/bin/pnpm"),
        Path("/usr/local/bin/pnpm"),
        Path("/usr/bin/pnpm"),
    ),
    "cargo": (
        Path("/opt/homebrew/bin/cargo"),
        Path("/usr/local/bin/cargo"),
        Path("/usr/bin/cargo"),
    ),
    "node": (
        Path("/opt/homebrew/bin/node"),
        Path("/usr/local/bin/node"),
        Path("/usr/bin/node"),
    ),
    "rustc": (
        Path("/opt/homebrew/bin/rustc"),
        Path("/usr/local/bin/rustc"),
        Path("/usr/bin/rustc"),
    ),
}

REQUIRED_TEST_ROLES = (
    "python_collection_partition",
    "python_correctness_coverage",
    "python_silver_coverage",
    "python_performance",
    "frontend_unit",
    "frontend_build",
    "rust_default",
    "rust_development",
)
PYTHON_TEST_ROLES = frozenset(REQUIRED_TEST_ROLES[:4])
CONTROLLED_PYTEST_ENVIRONMENT = {
    "MALBIT_EVAL_MOCK": "1",
    "MALBIT_FORBID_REAL_MODELS": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    "MALBIT_EXPECT_PRIVATE_EVAL_CORPORA": "0",
}
CANDIDATE_LIMITATIONS = (
    "This identity is evidence correlation, not release approval.",
    "A dirty-development candidate is mutable and not an immutable release.",
    "Local development evidence assumes its receipts, logs, and evidence directory were not maliciously rewritten.",
    "Authenticity still requires immutable signed CI and release evidence.",
    "Python site-packages, node_modules and the pnpm store, and the complete Cargo toolchain, linker, and config are not proven immutable.",
    "Role commands are trusted not to escape their POSIX process group; Windows termination covers only the direct child.",
    "Source fingerprints are observed before and after each role, not continuously; mutate-use-restore activity is not excluded.",
    "The role deadline starts before Popen, but the Popen syscall itself is not cancellable; a pathological OS launch can delay terminal evidence.",
    "If the evidence filesystem refuses both the primary and emergency writes, no terminal receipt can be persisted; the CLI fails nonzero instead.",
)
BINDING_LIMITATIONS = (
    "Local development evidence assumes receipts, logs, and the evidence directory were not maliciously rewritten.",
    "Immutable signed CI and release evidence remains required for authenticity.",
    "The current packaged silent receipt is development-instrumented and cannot prove immutable production runtime behavior.",
    "Python site-packages, node_modules and the pnpm store, and the complete Cargo toolchain, linker, and config are not proven immutable.",
    "Role commands are trusted not to escape their POSIX process group; Windows termination covers only the direct child.",
    "Source fingerprints are boundary observations and do not prove continuous source immutability.",
    "The role deadline includes measured launch time, but Python Popen itself is not cancellable or independently sandboxed.",
    "Total evidence-filesystem failure can prevent a terminal receipt; only the nonzero runner exit remains observable.",
)
# Core evidence starts from a deliberately small inherited environment.  HOME
# remains available for normal package caches and tool configuration; PATH is
# replaced below with reviewed tool locations.  Test semantics must otherwise
# come from the recorded command and controlled environment, not caller state.
CORE_ENVIRONMENT_ALLOWLIST = frozenset(
    {
        "HOME",
        "USER",
        "LOGNAME",
        "TMPDIR",
        "TMP",
        "TEMP",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
    }
)


class EvidenceError(RuntimeError):
    pass


def _require_exact_fields(value: Any, expected: frozenset[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        raise EvidenceError(f"{label} fields are invalid")


def _reject_unknown_fields(value: Any, expected: frozenset[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) - expected:
        raise EvidenceError(f"{label} fields are invalid")


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_utc(value: Any) -> dt.datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("timestamp is not canonical UTC")
    parsed = dt.datetime.fromisoformat(value.removesuffix("Z") + "+00:00")
    if parsed.utcoffset() != dt.timedelta(0):
        raise ValueError("timestamp is not UTC")
    return parsed


def _canonical(value: Any) -> bytes:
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


def _symlink_chain(path: Path) -> tuple[list[dict[str, str]], Path]:
    """Return every explicit link hop plus the final regular file.

    ``Path.resolve`` alone hides whether a trusted launcher was a mutable
    symlink.  Receipts retain that fact and verification reconstructs the same
    chain before accepting the target digest.
    """
    current = path.absolute()
    chain: list[dict[str, str]] = []
    seen: set[Path] = set()
    for _ in range(32):
        if current in seen:
            raise EvidenceError(f"executable symlink loop: {path}")
        seen.add(current)
        try:
            metadata = current.lstat()
        except OSError as exc:
            raise EvidenceError(f"trusted executable is unavailable: {path}") from exc
        if not stat.S_ISLNK(metadata.st_mode):
            if not stat.S_ISREG(metadata.st_mode) or not os.access(current, os.X_OK):
                raise EvidenceError(f"trusted executable is not executable: {current}")
            return chain, current
        target_text = os.readlink(current)
        chain.append({"path": str(current), "target": target_text})
        target = Path(target_text)
        next_path = target if target.is_absolute() else current.parent / target
        current = Path(os.path.normpath(os.fspath(next_path.absolute())))
    raise EvidenceError(f"executable symlink chain is too deep: {path}")


def _executable_record(requested: str, launch_path: Path) -> dict[str, Any]:
    chain, resolved = _symlink_chain(launch_path)
    return {
        "requested": requested,
        "launch_path": str(launch_path.absolute()),
        "resolved_path": str(resolved),
        "launch_path_is_symlink": bool(chain),
        "symlink_chain": chain,
        "sha256": _sha256_file(resolved),
        "byte_count": resolved.stat().st_size,
    }


def _trusted_named_executable(name: str) -> Path:
    for candidate in TRUSTED_EXECUTABLE_CANDIDATES.get(name, ()):
        try:
            _symlink_chain(candidate)
        except EvidenceError:
            continue
        return candidate.absolute()
    raise EvidenceError(f"no reviewed trusted executable is available for {name}")


def _core_executable_provenance(role: str, command: list[str]) -> dict[str, Any]:
    if role not in REQUIRED_TEST_ROLES:
        return {}
    if role in PYTHON_TEST_ROLES:
        launch_path = (MODULE_REPO_ROOT / "sidecar/.venv312/bin/python").absolute()
        delegated: list[dict[str, Any]] = []
    else:
        launch_path = _trusted_named_executable(command[0])
        delegated = []
        if role in {"frontend_unit", "frontend_build"}:
            # Homebrew's pnpm launcher uses ``#!/usr/bin/env node``.
            # Bind node and constrain PATH as well as binding pnpm itself.
            delegated.append(_executable_record("node", _trusted_named_executable("node")))
            if role == "frontend_build":
                delegated.append(_executable_record("pnpm", _trusted_named_executable("pnpm")))
        elif role in {"rust_default", "rust_development"}:
            delegated.append(_executable_record("rustc", _trusted_named_executable("rustc")))
    return {
        "schema": EXECUTABLE_PROVENANCE_SCHEMA,
        "primary": _executable_record(command[0], launch_path),
        "delegated": delegated,
    }


def _verify_core_executable_provenance(
    role: str, command: list[str], claimed: Any
) -> dict[str, Any]:
    expected = _core_executable_provenance(role, command)
    if claimed != expected:
        raise EvidenceError(f"candidate test role {role} executable provenance mismatch")
    return expected


def _execution_command(role: str, command: list[str], provenance: dict[str, Any]) -> list[str]:
    """Replace the PATH-sensitive token with its attested absolute launcher."""
    if role not in REQUIRED_TEST_ROLES:
        return command
    primary = provenance["primary"]
    # A Python venv is selected through the absolute launcher path and its
    # adjacent pyvenv.cfg; jumping directly to the symlink target would silently
    # leave the venv. The recorded link chain and target digest still bind it.
    executable = primary["launch_path"] if role in PYTHON_TEST_ROLES else primary["resolved_path"]
    return [executable, *command[1:]]


def _core_execution_path(provenance: dict[str, Any]) -> str:
    """Construct a reviewed PATH for subprocesses spawned by core tools."""
    directories = [
        str(Path(row["launch_path"]).parent)
        for row in [provenance["primary"], *provenance.get("delegated", [])]
    ]
    directories.extend(
        [
            "/opt/homebrew/bin",
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
            "/usr/sbin",
            "/sbin",
        ]
    )
    return os.pathsep.join(dict.fromkeys(directories))


def _test_execution_environment(
    role: str,
    provenance: dict[str, Any],
    controlled_environment: dict[str, str],
) -> dict[str, str]:
    inherited = os.environ.copy()
    if role in REQUIRED_TEST_ROLES:
        # An allowlist closes whole injection families, including PYTHON*,
        # NODE_OPTIONS/NODE_PATH, NPM_CONFIG_*/PNPM_*, CARGO_TARGET_*_RUNNER,
        # CARGO_BUILD_*, RUSTC_*_WRAPPER, loader preloads, and future variants.
        # In particular, frontend and Rust roles must not inherit a caller's
        # alternate loader, runner, compiler wrapper, or package-manager config.
        environment = {
            name: value
            for name, value in inherited.items()
            if name in CORE_ENVIRONMENT_ALLOWLIST or name.startswith("LC_")
        }
        environment["PATH"] = _core_execution_path(provenance)
    else:
        environment = inherited
    environment.update(controlled_environment)
    return environment


def _read_object(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise EvidenceError(f"evidence file is missing or unsafe: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"evidence file is unreadable: {path}") from exc
    if not isinstance(value, dict):
        raise EvidenceError(f"evidence file is not a JSON object: {path}")
    return value


def _write_new(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as handle:
            handle.write(_canonical(value))
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        os.close(descriptor)


def _replace_json(path: Path, value: dict[str, Any]) -> None:
    """Atomically publish mutable progress without following a destination link."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _execution_policy(role: str) -> dict[str, Any]:
    try:
        timeout = ROLE_TIMEOUT_SECONDS[role]
    except KeyError as exc:
        raise EvidenceError(f"test role has no execution timeout: {role!r}") from exc
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        raise EvidenceError(f"test role timeout is invalid: {role!r}")
    return {
        "timeout_seconds": timeout,
        "heartbeat_interval_seconds": HEARTBEAT_INTERVAL_SECONDS,
        "termination_grace_seconds": TERMINATION_GRACE_SECONDS,
        "termination_scope": (
            "same_posix_process_group" if os.name == "posix" else "direct_process_only"
        ),
        "escaped_process_sessions_contained": False,
        "timeout_starts_before_launch": True,
        "launch_call_cancellable": False,
    }


def _posix_process_group_exists(process_group: int) -> bool:
    try:
        os.killpg(process_group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_for_process_group_exit(
    process_group: int,
    timeout: float,
    process: subprocess.Popen[Any] | None = None,
) -> bool:
    deadline = time.monotonic() + timeout
    while True:
        # Reap the leader while observing its group. A dead-but-unreaped leader
        # keeps killpg(..., 0) true and previously made clean TERM exits look
        # like undrainable groups until the full grace expired.
        if process is not None:
            process.poll()
        if not _posix_process_group_exists(process_group):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))


def _terminate_test_process(process: subprocess.Popen[Any], grace: float) -> dict[str, Any]:
    """Drain the provable termination scope under finite shared deadlines."""
    same_group_observed = False
    if os.name == "posix":
        # The group can outlive its leader.  Never return merely because
        # Popen.poll() says the leader exited: that was the v4 descendant leak.
        leader_had_exited = process.poll() is not None
        same_group_observed = _posix_process_group_exists(process.pid)
        if same_group_observed:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            if not _wait_for_process_group_exit(process.pid, grace, process):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                drained = _wait_for_process_group_exit(process.pid, grace, process)
            else:
                drained = True
        else:
            drained = True
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            drained = False
        return {
            "termination_scope": "same_posix_process_group",
            "same_group_descendants_observed": (same_group_observed and leader_had_exited),
            "scope_drained": drained and not _posix_process_group_exists(process.pid),
            "escaped_process_sessions_contained": False,
        }

    if process.poll() is not None:  # pragma: no cover - Windows builders
        return {
            "termination_scope": "direct_process_only",
            "same_group_descendants_observed": False,
            "scope_drained": True,
            "escaped_process_sessions_contained": False,
        }
    try:
        process.terminate()  # pragma: no cover - Windows builders
    except (OSError, ProcessLookupError):
        pass
    try:
        process.wait(timeout=grace)
        return {
            "termination_scope": "direct_process_only",
            "same_group_descendants_observed": False,
            "scope_drained": True,
            "escaped_process_sessions_contained": False,
        }
    except subprocess.TimeoutExpired:
        pass
    try:
        process.kill()  # pragma: no cover - Windows builders
    except (OSError, ProcessLookupError):
        pass
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        # The receipt remains a failure.  Retaining the timeout fact is safer
        # than letting an un-reapable local process suppress terminal evidence.
        pass
    return {
        "termination_scope": "direct_process_only",
        "same_group_descendants_observed": False,
        "scope_drained": process.poll() is not None,
        "escaped_process_sessions_contained": False,
    }


def _run_bounded(
    command: list[str],
    *,
    cwd: Path,
    environment: dict[str, str],
    log: Any,
    progress_path: Path,
    candidate_id: str,
    role: str,
    policy: dict[str, Any],
    started_at: str,
) -> tuple[int, bool, int, str | None, str | None, str | None, dict[str, Any], dict[str, Any]]:
    """Run one role with heartbeat and explicitly scoped termination."""
    run_started = time.monotonic()
    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=os.name == "posix",
        )
    except Exception as exc:
        launch_elapsed = time.monotonic() - run_started
        detail = f"{type(exc).__name__}: {exc}"
        log.write(
            f"[candidate-evidence] role {role} launch failed: {detail}\n".encode("utf-8", "replace")
        )
        timing = {
            "launch_elapsed_seconds": launch_elapsed,
            "total_elapsed_seconds": time.monotonic() - run_started,
            "deadline_started_before_launch": True,
            "launch_call_cancellable": False,
        }
        cleanup = {
            "termination_scope": policy["termination_scope"],
            "same_group_descendants_observed": False,
            "scope_drained": True,
            "escaped_process_sessions_contained": False,
        }
        progress = {
            "schema": EXECUTION_PROGRESS_SCHEMA,
            "candidate_id": candidate_id,
            "role": role,
            "status": "launch_failed",
            "started_at": started_at,
            "updated_at": _utc_now(),
            "heartbeat_count": 1,
            "child_pid": None,
            "timed_out": False,
            "exit_code": 127,
            "cleanup": cleanup,
            "timing": timing,
            "runner_error": None,
            "evidence_failure_phase": None,
        }
        runner_error = None
        evidence_failure_phase = None
        try:
            _replace_json(progress_path, progress)
        except Exception as progress_exc:
            runner_error = f"{type(progress_exc).__name__}: {progress_exc}"
            evidence_failure_phase = "launch_failed_progress"
            log.write(
                (
                    "[candidate-evidence] launch-failure progress publication "
                    f"failed; emergency terminal path: {runner_error}\n"
                ).encode("utf-8", "replace")
            )
            progress |= {
                "updated_at": _utc_now(),
                "heartbeat_count": 2,
                "runner_error": runner_error,
                "evidence_failure_phase": evidence_failure_phase,
            }
            _replace_json(progress_path, progress)
        return (
            127,
            False,
            progress["heartbeat_count"],
            detail,
            runner_error,
            evidence_failure_phase,
            cleanup,
            timing,
        )
    timeout = float(policy["timeout_seconds"])
    heartbeat_interval = float(policy["heartbeat_interval_seconds"])
    launch_elapsed = time.monotonic() - run_started
    deadline = run_started + timeout
    heartbeat_count = 0

    def publish(
        status: str,
        *,
        timed_out: bool,
        exit_code: int | None,
        cleanup: dict[str, Any] | None = None,
        timing: dict[str, Any] | None = None,
    ) -> None:
        nonlocal heartbeat_count
        heartbeat_count += 1
        _replace_json(
            progress_path,
            {
                "schema": EXECUTION_PROGRESS_SCHEMA,
                "candidate_id": candidate_id,
                "role": role,
                "status": status,
                "started_at": started_at,
                "updated_at": _utc_now(),
                "heartbeat_count": heartbeat_count,
                "child_pid": process.pid,
                "timed_out": timed_out,
                "exit_code": exit_code,
                "cleanup": cleanup,
                "timing": timing,
            },
        )

    timed_out = False
    phase = "initial_progress"
    try:
        publish("running", timed_out=False, exit_code=None)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            try:
                exit_code = process.wait(timeout=min(heartbeat_interval, remaining))
                cleanup = _terminate_test_process(
                    process, float(policy["termination_grace_seconds"])
                )
                timing = {
                    "launch_elapsed_seconds": launch_elapsed,
                    "total_elapsed_seconds": time.monotonic() - run_started,
                    "deadline_started_before_launch": True,
                    "launch_call_cancellable": False,
                }
                phase = "completed_progress"
                publish(
                    "completed",
                    timed_out=False,
                    exit_code=exit_code,
                    cleanup=cleanup,
                    timing=timing,
                )
                return (
                    exit_code,
                    False,
                    heartbeat_count,
                    None,
                    None,
                    None,
                    cleanup,
                    timing,
                )
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    timed_out = True
                    break
                phase = "periodic_progress"
                publish("running", timed_out=False, exit_code=None)

        log.write(
            (
                f"\n[candidate-evidence] role {role} exceeded its "
                f"{timeout:g}s wall-clock limit; terminating process group\n"
            ).encode("utf-8")
        )
        log.flush()
        cleanup = _terminate_test_process(process, float(policy["termination_grace_seconds"]))
        exit_code = process.poll()
        if exit_code is None:
            exit_code = -int(getattr(signal, "SIGKILL", 9))
        timing = {
            "launch_elapsed_seconds": launch_elapsed,
            "total_elapsed_seconds": time.monotonic() - run_started,
            "deadline_started_before_launch": True,
            "launch_call_cancellable": False,
        }
        phase = "timeout_progress"
        publish(
            "timed_out",
            timed_out=True,
            exit_code=exit_code,
            cleanup=cleanup,
            timing=timing,
        )
        return (
            exit_code,
            timed_out,
            heartbeat_count,
            None,
            None,
            None,
            cleanup,
            timing,
        )
    except Exception as exc:
        cleanup = _terminate_test_process(process, float(policy["termination_grace_seconds"]))
        detail = f"{type(exc).__name__}: {exc}"
        log.write(
            (
                f"\n[candidate-evidence] role {role} evidence publication "
                f"failed; emergency terminal path: {detail}\n"
            ).encode("utf-8", "replace")
        )
        log.flush()
        exit_code = process.poll()
        if exit_code is None:
            exit_code = 125
        timing = {
            "launch_elapsed_seconds": launch_elapsed,
            "total_elapsed_seconds": time.monotonic() - run_started,
            "deadline_started_before_launch": True,
            "launch_call_cancellable": False,
        }
        heartbeat_count += 1
        # This is intentionally a second, independent write attempt. A
        # transient first/final heartbeat fault still yields terminal evidence.
        # If the filesystem refuses this too, propagate the OSError: no JSON
        # claim can honestly say a receipt exists when storage accepted none.
        _replace_json(
            progress_path,
            {
                "schema": EXECUTION_PROGRESS_SCHEMA,
                "candidate_id": candidate_id,
                "role": role,
                "status": "evidence_error",
                "started_at": started_at,
                "updated_at": _utc_now(),
                "heartbeat_count": heartbeat_count,
                "child_pid": process.pid,
                "timed_out": timed_out,
                "exit_code": exit_code,
                "cleanup": cleanup,
                "timing": timing,
                "runner_error": detail,
                "evidence_failure_phase": phase,
            },
        )
        return (
            exit_code,
            timed_out,
            heartbeat_count,
            None,
            detail,
            phase,
            cleanup,
            timing,
        )
    except BaseException:
        _terminate_test_process(process, float(policy["termination_grace_seconds"]))
        raise


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()


def current_identity(repo: Path) -> dict[str, Any]:
    source = fingerprint(repo)
    commit = _git(repo, "rev-parse", "HEAD")
    dirty = bool(_git(repo, "status", "--porcelain=v1", "--untracked-files=all"))
    core = {
        "source_fingerprint": source,
        "git_commit": commit,
        "git_dirty": dirty,
        "candidate_class": "dirty-development" if dirty else "clean-candidate",
        # This correlation tool never grants release authority, including for
        # a clean tree. The actual release gate is deliberately separate.
        "release_eligible": False,
    }
    return {**core, "candidate_id": _sha256_bytes(_canonical(core))}


def candidate_document(repo: Path) -> dict[str, Any]:
    value = {
        "schema": CANDIDATE_SCHEMA,
        "created_at": _utc_now(),
        **current_identity(repo),
        "limitations": list(CANDIDATE_LIMITATIONS),
    }
    value["payload_sha256"] = _sha256_bytes(_canonical(value))
    return value


def verify_candidate(value: dict[str, Any]) -> None:
    _require_exact_fields(value, CANDIDATE_FIELDS, "candidate")
    if value.get("schema") != CANDIDATE_SCHEMA:
        raise EvidenceError("candidate schema mismatch")
    if value.get("limitations") != list(CANDIDATE_LIMITATIONS):
        raise EvidenceError("candidate omits its development evidence limitations")
    claimed = value.get("payload_sha256")
    unsigned = dict(value)
    unsigned.pop("payload_sha256", None)
    if claimed != _sha256_bytes(_canonical(unsigned)):
        raise EvidenceError("candidate payload digest mismatch")
    source = value.get("source_fingerprint")
    if (
        not isinstance(source, dict)
        or set(source) != SOURCE_FINGERPRINT_FIELDS
        or source.get("schema") != "malbit-source-fingerprint-v1"
    ):
        raise EvidenceError("candidate source fingerprint is invalid")
    if (
        not isinstance(source.get("sha256"), str)
        or len(source["sha256"]) != 64
        or any(character not in "0123456789abcdef" for character in source["sha256"])
        or not isinstance(source.get("file_count"), int)
        or source["file_count"] < 1
        or not isinstance(source.get("byte_count"), int)
        or source["byte_count"] < 1
    ):
        raise EvidenceError("candidate source fingerprint fields are invalid")
    core = {
        "source_fingerprint": source,
        "git_commit": value.get("git_commit"),
        "git_dirty": value.get("git_dirty"),
        "candidate_class": value.get("candidate_class"),
        "release_eligible": value.get("release_eligible"),
    }
    if value.get("candidate_id") != _sha256_bytes(_canonical(core)):
        raise EvidenceError("candidate ID does not bind its identity")
    dirty = value.get("git_dirty")
    if not isinstance(dirty, bool):
        raise EvidenceError("candidate dirty state is invalid")
    expected_class = "dirty-development" if dirty else "clean-candidate"
    if value.get("candidate_class") != expected_class or value.get("release_eligible") is not False:
        raise EvidenceError("candidate is not explicitly classified as non-release")


def assert_current(repo: Path, candidate: dict[str, Any]) -> None:
    if current_identity(repo) != {
        key: candidate.get(key)
        for key in (
            "source_fingerprint",
            "git_commit",
            "git_dirty",
            "candidate_class",
            "release_eligible",
            "candidate_id",
        )
    }:
        raise EvidenceError("working tree no longer matches the candidate identity")


def _verify_payload(value: dict[str, Any], field: str = "payload_sha256") -> None:
    claimed = value.get(field)
    unsigned = dict(value)
    unsigned.pop(field, None)
    if claimed != _sha256_bytes(_canonical(unsigned)):
        raise EvidenceError(f"{value.get('schema', 'evidence')} payload digest mismatch")


def _artifact(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise EvidenceError(f"candidate test artifact is missing or unsafe: {path}")
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "byte_count": path.stat().st_size,
    }


def _coverage_json_summary(path: Path) -> dict[str, Any]:
    value = _read_object(path)
    files = value.get("files")
    totals = value.get("totals")
    if not isinstance(files, dict) or not files or not isinstance(totals, dict):
        raise EvidenceError("coverage JSON has no measured files or totals")
    fields = ("num_statements", "covered_lines", "missing_lines", "excluded_lines")
    if any(not isinstance(totals.get(field), int) for field in fields):
        raise EvidenceError("coverage JSON totals are invalid")
    statements = totals["num_statements"]
    covered = totals["covered_lines"]
    percent = totals.get("percent_covered")
    if (
        statements < 1
        or covered < 0
        or covered > statements
        or not isinstance(percent, (int, float))
        or not 0 <= percent <= 100
    ):
        raise EvidenceError("coverage JSON summary is invalid")
    return {field: totals[field] for field in fields} | {
        "percent_covered": percent,
        "measured_file_count": len(files),
    }


def _coverage_data_path(receipt_path: Path) -> Path:
    return receipt_path.with_suffix(receipt_path.suffix + ".coverage-data")


def _progress_path(receipt_path: Path) -> Path:
    return receipt_path.with_suffix(receipt_path.suffix + ".progress.json")


def _progress_artifact(path: Path) -> dict[str, Any]:
    value = _read_object(path)
    return _artifact(path) | {"summary": value}


def _silver_report_path(command: list[str], repo: Path = MODULE_REPO_ROOT) -> Path:
    prefix = "--cov-report=json:"
    matches = [item[len(prefix) :] for item in command if item.startswith(prefix)]
    if len(matches) != 1:
        raise EvidenceError("silver coverage command lacks one JSON report")
    path = Path(matches[0])
    return path if path.is_absolute() else repo / path


def _receipt_repo_root(path: Path) -> Path:
    absolute = path.absolute()
    for parent in absolute.parents:
        if parent.name == "results" and parent.parent.name == "eval":
            return parent.parent.parent
    raise EvidenceError("core test receipts must be stored under eval/results")


def _find_prior_ordinary_receipt(
    directory: Path, candidate: dict[str, Any]
) -> tuple[Path, dict[str, Any]]:
    matches: list[tuple[Path, dict[str, Any]]] = []
    for candidate_path in directory.glob("*.json"):
        try:
            value = _read_object(candidate_path)
            if (
                value.get("schema") == TEST_SCHEMA
                and value.get("role") == "python_correctness_coverage"
                and value.get("candidate_id") == candidate.get("candidate_id")
            ):
                verify_test_receipt(candidate_path, value, candidate)
                matches.append((candidate_path, value))
        except EvidenceError:
            continue
    if len(matches) != 1:
        raise EvidenceError(
            "silver coverage requires exactly one verified prior ordinary coverage receipt"
        )
    return matches[0]


def _verify_coverage_artifacts(
    receipt_path: Path, value: dict[str, Any], candidate: dict[str, Any]
) -> None:
    role = value.get("role")
    claimed = value.get("coverage_artifacts")
    if role not in {"python_correctness_coverage", "python_silver_coverage"}:
        if claimed is not None:
            raise EvidenceError(f"non-coverage receipt claims coverage artifacts: {receipt_path}")
        return
    if not isinstance(claimed, dict):
        raise EvidenceError(f"coverage receipt omits bound artifacts: {receipt_path}")
    data_row = claimed.get("coverage_data") or {}
    data_path = Path(str(data_row.get("path") or ""))
    if _artifact(data_path) != data_row:
        raise EvidenceError(f"coverage data artifact mismatch: {receipt_path}")
    if role == "python_correctness_coverage":
        if claimed.get("phase") != "ordinary" or set(claimed) != {
            "phase",
            "coverage_data",
        }:
            raise EvidenceError(f"ordinary coverage artifact shape is invalid: {receipt_path}")
        return
    if claimed.get("phase") != "silver-append":
        raise EvidenceError(f"silver coverage phase is invalid: {receipt_path}")
    prior = claimed.get("prior_ordinary_receipt") or {}
    prior_path = Path(str(prior.get("path") or ""))
    prior_value = _read_object(prior_path)
    verify_test_receipt(prior_path, prior_value, candidate)
    if prior_value.get("role") != "python_correctness_coverage":
        raise EvidenceError("silver coverage prior receipt has the wrong role")
    expected_prior = {
        "path": str(prior_path),
        "sha256": _sha256_file(prior_path),
        "payload_sha256": prior_value.get("payload_sha256"),
        "coverage_data": prior_value.get("coverage_artifacts", {}).get("coverage_data"),
    }
    if prior != expected_prior:
        raise EvidenceError("silver coverage prior receipt binding mismatch")
    try:
        out_of_order = _parse_utc(prior_value.get("completed_at")) > _parse_utc(
            value.get("started_at")
        )
    except ValueError as exc:
        raise EvidenceError("coverage receipt timestamps are invalid") from exc
    if out_of_order:
        raise EvidenceError("silver coverage did not run after ordinary coverage")
    report = claimed.get("coverage_json") or {}
    report_path = Path(str(report.get("path") or ""))
    if (
        report_path
        != _silver_report_path(
            value.get("command") or [], _receipt_repo_root(receipt_path)
        ).absolute()
    ):
        raise EvidenceError("silver coverage JSON path does not match its command")
    expected_report = _artifact(report_path) | {"summary": _coverage_json_summary(report_path)}
    if report != expected_report:
        raise EvidenceError("silver coverage JSON artifact mismatch")
    if set(claimed) != {
        "phase",
        "prior_ordinary_receipt",
        "coverage_data",
        "coverage_json",
    }:
        raise EvidenceError("silver coverage artifact shape is invalid")


def _validate_test_role_command(role: Any, command: Any) -> None:
    if role == "supplemental":
        return
    if role not in REQUIRED_TEST_ROLES:
        raise EvidenceError(f"unknown candidate test role: {role!r}")
    if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
        raise EvidenceError(f"candidate test role {role} has an invalid command")
    if not command or command[0] == "--":
        raise EvidenceError(f"candidate test role {role} has an unnormalized command")
    executable_index = 0
    if Path(command[0]).name == "env":
        raise EvidenceError(
            f"candidate test role {role} must use the receipt-controlled environment"
        )
    python_prefix = command[executable_index : executable_index + 3]
    expected_python = (MODULE_REPO_ROOT / "sidecar/.venv312/bin/python").absolute()
    supplied_python = Path(python_prefix[0]) if python_prefix else Path()
    if python_prefix and not supplied_python.is_absolute():
        supplied_python = (MODULE_REPO_ROOT / supplied_python).absolute()
    is_python = bool(python_prefix) and supplied_python == expected_python
    if role == "python_collection_partition":
        script = command[executable_index + 1] if len(command) > executable_index + 1 else ""
        if (
            not is_python
            or Path(script).as_posix() != "scripts/verify_pytest_partition.py"
            or len(command) != 2
        ):
            raise EvidenceError("collection-partition role did not run its verifier")
        return
    if role == "frontend_unit":
        if command != ["pnpm", "test"]:
            raise EvidenceError("frontend-unit role must run the complete pnpm test suite")
        return
    if role == "frontend_build":
        if command != ["sh", "-c", "pnpm typecheck && pnpm build"]:
            raise EvidenceError("frontend-build role must typecheck and build")
        return
    if role in {"rust_default", "rust_development"}:
        expected = [
            "cargo",
            "test",
            "--manifest-path",
            "src-tauri/Cargo.toml",
            "--locked",
        ]
        if role == "rust_development":
            expected.extend(["--features", "development-runtime"])
        if command != expected:
            raise EvidenceError(f"candidate test role {role} must run its exact cargo suite")
        return
    if not is_python or python_prefix[1:] != ["-m", "pytest"]:
        raise EvidenceError(f"candidate test role {role} did not run pytest")
    pytest_prefix = command[: executable_index + 3]
    common = ["--strict-markers", "-m", "not allow_real_models"]
    silver = "eval/tests/test_silver_consensus.py"
    if role == "python_correctness_coverage":
        roots = [
            "sidecar/tests",
            "eval/tests",
            "implementation/registry/tests",
            "audiocap/tests",
            "learning/tests",
            "scripts/tests",
        ]
        expected = [
            *pytest_prefix,
            *roots,
            f"--ignore={silver}",
            *common,
            "-p",
            "pytest_cov",
            "--cov=sidecar",
            "--cov-report=",
            "-q",
        ]
        if command != expected:
            raise EvidenceError("ordinary Python coverage command is not canonical")
    elif role == "python_silver_coverage":
        from scripts.verify_pytest_partition import TIMED_NODE_IDS

        expected_prefix = [
            *pytest_prefix,
            silver,
            *(f"--deselect={node}" for node in TIMED_NODE_IDS),
            *common,
            "-p",
            "pytest_cov",
            "--cov=sidecar",
            "--cov-append",
            "--cov-report=term-missing:skip-covered",
            "-q",
        ]
        if (
            command[: len(expected_prefix)] != expected_prefix
            or len(command) != len(expected_prefix) + 1
        ):
            raise EvidenceError("silver coverage command is not canonical")
        report = command[-1]
        prefix = "--cov-report=json:"
        if not report.startswith(prefix) or not report[len(prefix) :]:
            raise EvidenceError("silver coverage command lacks its JSON report")
        report_path = Path(report[len(prefix) :])
        if not report_path.is_absolute():
            report_path = MODULE_REPO_ROOT / report_path
        try:
            report_path.resolve().relative_to((MODULE_REPO_ROOT / "eval/results").resolve())
        except ValueError as exc:
            raise EvidenceError("silver coverage report escapes eval/results") from exc
    else:
        from scripts.verify_pytest_partition import TIMED_NODE_IDS

        expected = [*pytest_prefix, *TIMED_NODE_IDS, *common, "-q"]
        if command != expected:
            raise EvidenceError("performance command is not canonical")


def verify_test_receipt(path: Path, value: dict[str, Any], candidate: dict[str, Any]) -> None:
    role = value.get("role")
    expected_fields = TEST_RECEIPT_FIELDS | (
        {"coverage_artifacts"}
        if role in {"python_correctness_coverage", "python_silver_coverage"}
        else set()
    )
    expected_fields = frozenset(expected_fields)
    _reject_unknown_fields(value, expected_fields, "candidate test receipt")
    if value.get("schema") != TEST_SCHEMA or value.get("outcome") != "pass":
        raise EvidenceError(f"test receipt is not passing: {path}")
    _verify_payload(value)
    if value.get("candidate_id") != candidate.get("candidate_id"):
        raise EvidenceError(f"test receipt candidate mismatch: {path}")
    if value.get("exit_code") != 0 or value.get("working_directory") != ".":
        raise EvidenceError(f"passing test receipt execution fields are inconsistent: {path}")
    if value.get("timed_out") is not False:
        raise EvidenceError(f"passing test receipt claims a timeout: {path}")
    if value.get("launch_error") is not None:
        raise EvidenceError(f"passing test receipt claims a launch error: {path}")
    if value.get("runner_error") is not None:
        raise EvidenceError(f"passing test receipt claims a runner error: {path}")
    if value.get("evidence_failure_phase") is not None:
        raise EvidenceError(f"passing test receipt claims an evidence failure: {path}")
    expected_policy = _execution_policy(str(value.get("role")))
    if value.get("execution_policy") != expected_policy:
        raise EvidenceError(f"test receipt execution policy mismatch: {path}")
    cleanup_value = value.get("execution_cleanup")
    if not isinstance(cleanup_value, dict):
        raise EvidenceError(f"test receipt execution cleanup mismatch: {path}")
    expected_cleanup = {
        "termination_scope": expected_policy["termination_scope"],
        "same_group_descendants_observed": cleanup_value.get("same_group_descendants_observed"),
        "scope_drained": True,
        "escaped_process_sessions_contained": False,
    }
    if cleanup_value != expected_cleanup or not isinstance(
        expected_cleanup["same_group_descendants_observed"], bool
    ):
        raise EvidenceError(f"test receipt execution cleanup mismatch: {path}")
    timing = value.get("execution_timing")
    if not isinstance(timing, dict) or set(timing) != EXECUTION_TIMING_FIELDS:
        raise EvidenceError(f"test receipt execution timing mismatch: {path}")
    launch_elapsed = timing.get("launch_elapsed_seconds")
    total_elapsed = timing.get("total_elapsed_seconds")
    if (
        not isinstance(launch_elapsed, (int, float))
        or isinstance(launch_elapsed, bool)
        or launch_elapsed < 0
        or not isinstance(total_elapsed, (int, float))
        or isinstance(total_elapsed, bool)
        or total_elapsed < launch_elapsed
        or total_elapsed
        > (
            expected_policy["timeout_seconds"]
            + 2 * expected_policy["termination_grace_seconds"]
            + 0.5
        )
        or timing.get("deadline_started_before_launch") is not True
        or timing.get("launch_call_cancellable") is not False
    ):
        raise EvidenceError(f"test receipt execution timing mismatch: {path}")
    if value.get("source_observation") != {
        "strategy": "before_after_fingerprint",
        "continuous_immutability_proven": False,
    }:
        raise EvidenceError(f"test receipt source observation overclaims: {path}")
    if value.get("claims") != {
        "tests_passed": True,
        "source_matches_candidate_at_boundaries": True,
        "continuous_source_immutability_proven": False,
        "release_approved": False,
    }:
        raise EvidenceError(f"passing test receipt claims are inconsistent: {path}")
    try:
        started = _parse_utc(value["started_at"])
        completed = _parse_utc(value["completed_at"])
        if completed < started:
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise EvidenceError(f"test receipt timestamps are invalid: {path}") from exc
    _validate_test_role_command(value.get("role"), value.get("command"))
    _verify_core_executable_provenance(
        value.get("role"), value.get("command"), value.get("executable_provenance")
    )
    _verify_coverage_artifacts(path, value, candidate)
    expected_environment = (
        dict(CONTROLLED_PYTEST_ENVIRONMENT) if value.get("role") in PYTHON_TEST_ROLES else {}
    )
    if value.get("role") in {"python_correctness_coverage", "python_silver_coverage"}:
        expected_environment["COVERAGE_FILE"] = value["coverage_artifacts"]["coverage_data"]["path"]
    if value.get("controlled_environment") != expected_environment:
        raise EvidenceError(f"test receipt controlled environment mismatch: {path}")
    if value.get("source_fingerprint_before") != candidate.get("source_fingerprint") or value.get(
        "source_fingerprint_after"
    ) != candidate.get("source_fingerprint"):
        raise EvidenceError(f"test receipt source mismatch: {path}")
    log = value.get("log") or {}
    if not isinstance(log, dict) or set(log) != TEST_LOG_FIELDS:
        raise EvidenceError(f"test receipt log shape mismatch: {path}")
    name = log.get("name")
    if not isinstance(name, str) or Path(name).name != name:
        raise EvidenceError(f"test receipt log name is unsafe: {path}")
    log_path = path.parent / name
    if log_path.is_symlink() or not log_path.is_file():
        raise EvidenceError(f"test receipt log is missing: {path}")
    if log_path.stat().st_size != log.get("byte_count") or _sha256_file(log_path) != log.get(
        "sha256"
    ):
        raise EvidenceError(f"test receipt log digest mismatch: {path}")
    progress = value.get("progress") or {}
    progress_path = _progress_path(path).absolute()
    if Path(str(progress.get("path") or "")) != progress_path:
        raise EvidenceError(f"test receipt progress path mismatch: {path}")
    if _progress_artifact(progress_path) != progress:
        raise EvidenceError(f"test receipt progress artifact mismatch: {path}")
    summary = progress.get("summary") or {}
    _require_exact_fields(summary, PROGRESS_FIELDS, "candidate test progress")
    progress_timing = summary.get("timing")
    if not isinstance(progress_timing, dict) or set(progress_timing) != EXECUTION_TIMING_FIELDS:
        raise EvidenceError(f"test receipt progress timing is invalid: {path}")
    try:
        progress_started = _parse_utc(summary.get("started_at"))
        progress_updated = _parse_utc(summary.get("updated_at"))
        progress_timestamps_valid = (
            progress_started == started and progress_started <= progress_updated <= completed
        )
    except ValueError:
        progress_timestamps_valid = False
    if (
        summary.get("schema") != EXECUTION_PROGRESS_SCHEMA
        or summary.get("candidate_id") != candidate.get("candidate_id")
        or summary.get("role") != value.get("role")
        or summary.get("status") != "completed"
        or summary.get("timed_out") is not False
        or summary.get("exit_code") != 0
        or summary.get("cleanup") != value.get("execution_cleanup")
        or summary.get("timing") != timing
        or not isinstance(summary.get("heartbeat_count"), int)
        or summary["heartbeat_count"] < 2
        or not isinstance(summary.get("child_pid"), int)
        or summary["child_pid"] <= 0
        or not progress_timestamps_valid
    ):
        raise EvidenceError(f"test receipt progress summary is invalid: {path}")
    _require_exact_fields(value, expected_fields, "candidate test receipt")


def _install_binding(
    path: Path, candidate: dict[str, Any], repo: Path | None = None
) -> dict[str, Any]:
    value = _read_object(path)
    mode = value.get("install_mode")
    if mode == "dev-checkout":
        expected_fields = INSTALL_PROVENANCE_COMMON_FIELDS | {
            "sidecar_dir",
            "native_helpers",
        }
        expected_writer = "scripts/install.sh"
        expected_immutable = False
    elif mode == "production":
        expected_fields = INSTALL_PROVENANCE_COMMON_FIELDS | PRODUCTION_INSTALL_PROVENANCE_FIELDS
        expected_writer = "scripts/install.sh --production"
        expected_immutable = True
    else:
        raise EvidenceError("install provenance mode is invalid")
    _require_exact_fields(value, frozenset(expected_fields), "install provenance")
    if (
        type(value.get("schema_version")) is not int
        or value["schema_version"] != 1
        or value.get("installed_by") != expected_writer
        or not isinstance(value.get("note"), str)
        or not value["note"]
        or value.get("immutable_runtime") is not expected_immutable
    ):
        raise EvidenceError("install provenance schema is invalid")
    source = candidate["source_fingerprint"]
    expected = {
        "source_commit": candidate["git_commit"],
        "source_fingerprint_schema": source["schema"],
        "source_fingerprint_sha256": source["sha256"],
        "source_fingerprint_file_count": source["file_count"],
        "source_fingerprint_byte_count": source["byte_count"],
    }
    if any(value.get(key) != wanted for key, wanted in expected.items()):
        raise EvidenceError("install provenance does not match the candidate")
    if (
        type(value.get("source_fingerprint_file_count")) is not int
        or value["source_fingerprint_file_count"] < 1
        or value["source_fingerprint_file_count"] > 100_000
        or type(value.get("source_fingerprint_byte_count")) is not int
        or value["source_fingerprint_byte_count"] < 1
        or value["source_fingerprint_byte_count"] > 512 * 1024 * 1024
    ):
        raise EvidenceError("install provenance source counts are invalid")
    immutable = value.get("immutable_runtime")
    if candidate.get("git_dirty") is True and (mode != "dev-checkout" or immutable is not False):
        raise EvidenceError("dirty candidate install falsely claims immutable production mode")
    if mode == "dev-checkout":
        if immutable is not False or value.get("native_helpers") != "bundled-per-install":
            raise EvidenceError("development install provenance shape is invalid")
        if repo is not None:
            try:
                sidecar_dir = Path(str(value.get("sidecar_dir") or "")).resolve(strict=True)
            except OSError as exc:
                raise EvidenceError("development install sidecar path is unavailable") from exc
            if sidecar_dir != (repo / "sidecar").resolve(strict=True):
                raise EvidenceError("development install points at a different checkout")
    else:
        signer_fields = (
            value.get("signer_identity"),
            value.get("signer_designated_requirement"),
            value.get("signer_team_identifier"),
        )
        if (
            immutable is not True
            or value.get("install_receipt_schema") != "malbit-macos-production-install-receipt-v1"
            or type(value.get("app_tree_inventory_schema_version")) is not int
            or value["app_tree_inventory_schema_version"] != 3
            or not _valid_sha256(value.get("app_tree_inventory_sha256"))
            or type(value.get("app_tree_artifact_count")) is not int
            or not 1 <= value["app_tree_artifact_count"] <= 1_000_000
            or type(value.get("app_tree_total_bytes")) is not int
            or value["app_tree_total_bytes"] < 1
            or not _valid_sha256(value.get("headless_build_identity_sha256"))
            or any(
                not isinstance(field, str)
                or not field
                or field != field.strip()
                or any(ord(character) < 32 or ord(character) == 127 for character in field)
                for field in signer_fields
            )
            or len(value["signer_identity"]) > 2_048
            or len(value["signer_designated_requirement"]) > 16_384
            or not value["signer_designated_requirement"].startswith("identifier ")
            or (
                value["signer_team_identifier"] != "not set"
                and (
                    len(value["signer_team_identifier"]) != 10
                    or any(
                        character not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                        for character in value["signer_team_identifier"]
                    )
                )
            )
        ):
            raise EvidenceError("production install provenance binding is invalid")
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "install_mode": mode,
        "immutable_runtime": immutable,
    }


def _silent_binding(path: Path, candidate: dict[str, Any]) -> dict[str, Any]:
    value = _read_object(path)
    try:
        verify_silent_receipt(value)
    except Exception as exc:
        raise EvidenceError(f"silent receipt is invalid: {path}: {exc}") from exc
    if (value.get("provenance") or {}).get("source_fingerprint") != candidate.get(
        "source_fingerprint"
    ):
        raise EvidenceError(f"silent receipt candidate mismatch: {path}")
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "receipt_payload_sha256": value.get("receipt_payload_sha256"),
    }


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _packaged_silent_binding(
    path: Path,
    candidate: dict[str, Any],
    install_path: Path,
) -> dict[str, Any]:
    # Lazy import preserves the original snapshot/test/bind behavior on a
    # machine that does not have the packaged harness's WebSocket dependency.
    try:
        from scripts import packaged_silent_e2e
    except Exception as exc:
        raise EvidenceError("packaged silent receipt verifier is unavailable") from exc

    value = _read_object(path)
    try:
        packaged_silent_e2e.verify_receipt(value)
    except Exception as exc:
        raise EvidenceError(f"packaged silent receipt is invalid: {path}: {exc}") from exc

    checks = value.get("checks") or {}
    binding = checks.get("binding") or {}
    source = candidate["source_fingerprint"]
    if binding.get("current_source_fingerprint") != source:
        raise EvidenceError("packaged silent receipt source fingerprint mismatch")

    install_summary = _install_binding(install_path, candidate)
    installed = _read_object(install_path)
    if (
        install_summary.get("install_mode") != "dev-checkout"
        or install_summary.get("immutable_runtime") is not False
        or binding.get("headless_build_identity", {}).get("development_runtime") is not True
    ):
        raise EvidenceError(
            "the packaged silent receipt is development-instrumented evidence; "
            "it cannot prove an immutable production install"
        )
    if binding.get("installed_provenance") != installed:
        raise EvidenceError("packaged silent receipt embedded a different install provenance")
    install_sha256 = _sha256_file(install_path)
    if binding.get("installed_provenance_sha256") != install_sha256:
        raise EvidenceError("packaged silent receipt install-provenance hash mismatch")
    recorded_install_path = binding.get("installed_provenance_path")
    if (
        not isinstance(recorded_install_path, str)
        or Path(recorded_install_path).resolve() != install_path.resolve()
    ):
        raise EvidenceError("packaged silent receipt install-provenance path mismatch")

    # All runtime, identity, close, source-stability, refusal, and sentinel
    # semantics are intentionally owned by the standalone verifier above.
    # Keeping a second looser interpretation here previously allowed the
    # evidence binder and direct CLI verification to disagree.
    app_binary_sha256 = binding["app_binary_sha256"]
    codesign = binding["codesign"]

    return {
        "evidence_class": "development-instrumented-package",
        "path": str(path),
        "sha256": _sha256_file(path),
        "receipt_payload_sha256": value.get("receipt_payload_sha256"),
        "source_fingerprint_sha256": source["sha256"],
        "installed_provenance_sha256": install_sha256,
        "app_binary_sha256": app_binary_sha256,
        "bundle_identifier": binding.get("bundle_identifier"),
        "codesign": codesign,
        "phases": list((checks.get("phases") or {}).keys()),
        "staged_sidecar_tree_sha256": checks["staged_runtime_source"]["manifest"]["tree_sha256"],
        "staged_base_glossary_tree_sha256": checks["staged_base_glossary"]["manifest"][
            "tree_sha256"
        ],
        "native_close_event_verified": True,
        "explicit_refresh_success_verified": True,
    }


def _test_binding(path: Path, candidate: dict[str, Any]) -> dict[str, Any]:
    value = _read_object(path)
    verify_test_receipt(path, value, candidate)
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "payload_sha256": value.get("payload_sha256"),
        "role": value.get("role"),
        "command": value.get("command"),
        "executable_provenance": value.get("executable_provenance"),
        "log_sha256": (value.get("log") or {}).get("sha256"),
    }


def _verify_core_test_roles(rows: list[dict[str, Any]]) -> None:
    core_roles = [row.get("role") for row in rows if row.get("role") in REQUIRED_TEST_ROLES]
    if sorted(core_roles) != sorted(REQUIRED_TEST_ROLES):
        raise EvidenceError(
            "binding requires each core test role exactly once: "
            f"expected={list(REQUIRED_TEST_ROLES)!r}, observed={core_roles!r}"
        )
    core_rows = [row for row in rows if row.get("role") in REQUIRED_TEST_ROLES]
    receipt_paths = [row.get("path") for row in core_rows]
    log_digests = [row.get("log_sha256") for row in core_rows]
    if len(set(receipt_paths)) != len(receipt_paths):
        raise EvidenceError("core test roles must use distinct receipt paths")
    if len(set(log_digests)) != len(log_digests):
        raise EvidenceError("core test roles must use distinct test logs")


def make_binding(
    repo: Path,
    candidate_path: Path,
    install_path: Path,
    silent_paths: list[Path],
    test_paths: list[Path],
    packaged_silent_path: Path | None = None,
) -> dict[str, Any]:
    candidate = _read_object(candidate_path)
    verify_candidate(candidate)
    assert_current(repo, candidate)
    if not silent_paths or not test_paths:
        raise EvidenceError("binding requires at least one silent and one test receipt")
    test_receipts = [_test_binding(path, candidate) for path in test_paths]
    _verify_core_test_roles(test_receipts)
    install_binding = _install_binding(install_path, candidate, repo)
    if install_binding["install_mode"] == "production" and packaged_silent_path is None:
        raise EvidenceError(
            "production install evidence requires a future immutable-production "
            "packaged receipt; the current packaged silent schema is "
            "development-instrumented only"
        )
    value = {
        "schema": BINDING_SCHEMA,
        "created_at": _utc_now(),
        "candidate": {
            "path": str(candidate_path),
            "sha256": _sha256_file(candidate_path),
            "candidate_id": candidate["candidate_id"],
            "source_fingerprint": candidate["source_fingerprint"],
            "git_commit": candidate["git_commit"],
            "git_dirty": candidate["git_dirty"],
            "candidate_class": candidate["candidate_class"],
            "release_eligible": candidate["release_eligible"],
        },
        "install_provenance": install_binding,
        "silent_receipts": [_silent_binding(path, candidate) for path in silent_paths],
        "test_receipts": test_receipts,
        "conclusions": {
            "all_evidence_bound_to_exact_current_source": True,
            "immutable_release_proven": False,
            "production_readiness_proven": False,
        },
        "limitations": list(BINDING_LIMITATIONS),
    }
    if packaged_silent_path is not None:
        value["packaged_silent_receipt"] = _packaged_silent_binding(
            packaged_silent_path, candidate, install_path
        )
    value["payload_sha256"] = _sha256_bytes(_canonical(value))
    return value


def verify_binding(repo: Path, binding_path: Path) -> dict[str, Any]:
    value = _read_object(binding_path)
    expected_binding_fields = BINDING_FIELDS | (
        {"packaged_silent_receipt"} if "packaged_silent_receipt" in value else set()
    )
    _require_exact_fields(value, frozenset(expected_binding_fields), "candidate evidence binding")
    if value.get("schema") != BINDING_SCHEMA:
        raise EvidenceError("binding schema mismatch")
    _verify_payload(value)
    candidate_row = value.get("candidate") or {}
    candidate_path = Path(str(candidate_row.get("path") or ""))
    candidate = _read_object(candidate_path)
    verify_candidate(candidate)
    assert_current(repo, candidate)
    if candidate_row != {
        "path": str(candidate_path),
        "sha256": _sha256_file(candidate_path),
        "candidate_id": candidate["candidate_id"],
        "source_fingerprint": candidate["source_fingerprint"],
        "git_commit": candidate["git_commit"],
        "git_dirty": candidate["git_dirty"],
        "candidate_class": candidate["candidate_class"],
        "release_eligible": candidate["release_eligible"],
    }:
        raise EvidenceError("binding candidate artifact mismatch")
    install_row = value.get("install_provenance") or {}
    if _install_binding(Path(str(install_row.get("path") or "")), candidate, repo) != install_row:
        raise EvidenceError("binding install artifact mismatch")
    if install_row.get("install_mode") == "production" and "packaged_silent_receipt" not in value:
        raise EvidenceError(
            "production install evidence requires a future immutable-production "
            "packaged receipt; the current packaged silent schema is "
            "development-instrumented only"
        )
    silent_rows = value.get("silent_receipts")
    test_rows = value.get("test_receipts")
    if not isinstance(silent_rows, list) or not silent_rows:
        raise EvidenceError("binding has no silent receipts")
    if not isinstance(test_rows, list) or not test_rows:
        raise EvidenceError("binding has no test receipts")
    if [
        _silent_binding(Path(str(row.get("path") or "")), candidate) for row in silent_rows
    ] != silent_rows:
        raise EvidenceError("binding silent artifact mismatch")
    if [
        _test_binding(Path(str(row.get("path") or "")), candidate) for row in test_rows
    ] != test_rows:
        raise EvidenceError("binding test artifact mismatch")
    _verify_core_test_roles(test_rows)
    if "packaged_silent_receipt" in value:
        packaged_row = value.get("packaged_silent_receipt")
        if not isinstance(packaged_row, dict):
            raise EvidenceError("binding packaged silent artifact is invalid")
        install_path = Path(str(install_row.get("path") or ""))
        if (
            _packaged_silent_binding(
                Path(str(packaged_row.get("path") or "")), candidate, install_path
            )
            != packaged_row
        ):
            raise EvidenceError("binding packaged silent artifact mismatch")
    if value.get("conclusions") != {
        "all_evidence_bound_to_exact_current_source": True,
        "immutable_release_proven": False,
        "production_readiness_proven": False,
    }:
        raise EvidenceError("binding conclusions overclaim evidence")
    if value.get("limitations") != list(BINDING_LIMITATIONS):
        raise EvidenceError("binding omits its local evidence trust boundary")
    return value


def run_test(
    repo: Path,
    candidate_path: Path,
    receipt_path: Path,
    command: list[str],
    *,
    role: str = "supplemental",
) -> dict[str, Any]:
    candidate = _read_object(candidate_path)
    verify_candidate(candidate)
    assert_current(repo, candidate)
    if not command:
        raise EvidenceError("test command is empty")
    if command[0] == "--":
        command = command[1:]
    if not command:
        raise EvidenceError("test command is empty")
    _validate_test_role_command(role, command)
    executable_provenance = _core_executable_provenance(role, command)
    coverage_data_path: Path | None = None
    prior_ordinary: tuple[Path, dict[str, Any]] | None = None
    if role in {"python_correctness_coverage", "python_silver_coverage"}:
        coverage_data_path = _coverage_data_path(receipt_path).absolute()
        if coverage_data_path.exists() or coverage_data_path.is_symlink():
            raise EvidenceError("coverage data artifact already exists")
        if role == "python_silver_coverage":
            prior_ordinary = _find_prior_ordinary_receipt(receipt_path.parent, candidate)
            report_path = _silver_report_path(command, repo)
            if report_path.exists() or report_path.is_symlink():
                raise EvidenceError("silver coverage JSON artifact already exists")
            prior_data = Path(prior_ordinary[1]["coverage_artifacts"]["coverage_data"]["path"])
            shutil.copyfile(prior_data, coverage_data_path)
    log_path = receipt_path.with_suffix(receipt_path.suffix + ".log")
    progress_path = _progress_path(receipt_path).absolute()
    if (
        receipt_path.exists()
        or log_path.exists()
        or progress_path.exists()
        or receipt_path.is_symlink()
        or log_path.is_symlink()
        or progress_path.is_symlink()
    ):
        raise EvidenceError("test receipt, log, or progress already exists")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now()
    before = fingerprint(repo)
    policy = _execution_policy(role)
    log_descriptor = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(log_descriptor, "wb") as log:
        # Pytest's implicit option/plugin environment can silently turn a full
        # command into collect-only, filtered, or differently instrumented
        # work. Core evidence always starts from the command recorded below.
        controlled_environment = (
            dict(CONTROLLED_PYTEST_ENVIRONMENT) if role in PYTHON_TEST_ROLES else {}
        )
        if coverage_data_path is not None:
            controlled_environment["COVERAGE_FILE"] = str(coverage_data_path)
        execution_environment = _test_execution_environment(
            role, executable_provenance, controlled_environment
        )
        (
            exit_code,
            timed_out,
            _heartbeat_count,
            launch_error,
            runner_error,
            evidence_failure_phase,
            execution_cleanup,
            execution_timing,
        ) = _run_bounded(
            _execution_command(role, command, executable_provenance),
            cwd=repo,
            environment=execution_environment,
            log=log,
            progress_path=progress_path,
            candidate_id=candidate["candidate_id"],
            role=role,
            policy=policy,
            started_at=started_at,
        )
        log.flush()
        os.fsync(log.fileno())
    after = fingerprint(repo)
    outcome = (
        "pass"
        if not timed_out
        and exit_code == 0
        and runner_error is None
        and execution_cleanup["scope_drained"]
        and before == after == candidate["source_fingerprint"]
        else "fail"
    )
    coverage_artifacts: dict[str, Any] | None = None
    if outcome == "pass" and coverage_data_path is not None:
        coverage_artifacts = {
            "phase": "ordinary",
            "coverage_data": _artifact(coverage_data_path),
        }
        if role == "python_silver_coverage":
            assert prior_ordinary is not None
            prior_path, prior_value = prior_ordinary
            report_path = _silver_report_path(command, repo)
            coverage_artifacts = {
                "phase": "silver-append",
                "prior_ordinary_receipt": {
                    "path": str(prior_path),
                    "sha256": _sha256_file(prior_path),
                    "payload_sha256": prior_value.get("payload_sha256"),
                    "coverage_data": prior_value["coverage_artifacts"]["coverage_data"],
                },
                "coverage_data": _artifact(coverage_data_path),
                "coverage_json": _artifact(report_path)
                | {"summary": _coverage_json_summary(report_path)},
            }
    value = {
        "schema": TEST_SCHEMA,
        "outcome": outcome,
        "started_at": started_at,
        "completed_at": _utc_now(),
        "candidate_id": candidate["candidate_id"],
        "role": role,
        "controlled_environment": controlled_environment,
        "execution_policy": policy,
        "timed_out": timed_out,
        "launch_error": launch_error,
        "runner_error": runner_error,
        "evidence_failure_phase": evidence_failure_phase,
        "execution_cleanup": execution_cleanup,
        "execution_timing": execution_timing,
        "source_observation": {
            "strategy": "before_after_fingerprint",
            "continuous_immutability_proven": False,
        },
        "source_fingerprint_before": before,
        "source_fingerprint_after": after,
        "command": command,
        "executable_provenance": executable_provenance,
        "working_directory": ".",
        "exit_code": exit_code,
        "log": {
            "name": log_path.name,
            "sha256": _sha256_file(log_path),
            "byte_count": log_path.stat().st_size,
        },
        "progress": _progress_artifact(progress_path),
        "claims": {
            "tests_passed": (
                not timed_out
                and exit_code == 0
                and runner_error is None
                and execution_cleanup["scope_drained"]
            ),
            "source_matches_candidate_at_boundaries": before == after,
            "continuous_source_immutability_proven": False,
            "release_approved": False,
        },
    }
    if coverage_artifacts is not None:
        value["coverage_artifacts"] = coverage_artifacts
    value["payload_sha256"] = _sha256_bytes(_canonical(value))
    _write_new(receipt_path, value)
    if outcome != "pass":
        raise EvidenceError(f"candidate test failed or source changed; see {receipt_path}")
    return value


def _repo() -> Path:
    return MODULE_REPO_ROOT


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    snapshot = sub.add_parser("snapshot")
    snapshot.add_argument("--output", type=Path, required=True)
    test = sub.add_parser("run-test")
    test.add_argument("--candidate", type=Path, required=True)
    test.add_argument("--receipt", type=Path, required=True)
    test.add_argument("--role", default="supplemental")
    test.add_argument("command", nargs=argparse.REMAINDER)
    bind = sub.add_parser("bind")
    bind.add_argument("--candidate", type=Path, required=True)
    bind.add_argument("--install-provenance", type=Path, required=True)
    bind.add_argument("--silent-receipt", type=Path, action="append", required=True)
    bind.add_argument("--test-receipt", type=Path, action="append", required=True)
    bind.add_argument("--packaged-silent-receipt", type=Path)
    bind.add_argument("--output", type=Path, required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--binding", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    repo = _repo()
    try:
        if args.operation == "snapshot":
            value = candidate_document(repo)
            _write_new(args.output.resolve(), value)
        elif args.operation == "run-test":
            value = run_test(
                repo,
                args.candidate.resolve(),
                args.receipt.resolve(),
                args.command,
                role=args.role,
            )
        elif args.operation == "bind":
            value = make_binding(
                repo,
                args.candidate.resolve(),
                args.install_provenance.resolve(),
                [path.resolve() for path in args.silent_receipt],
                [path.resolve() for path in args.test_receipt],
                args.packaged_silent_receipt.resolve() if args.packaged_silent_receipt else None,
            )
            _write_new(args.output.resolve(), value)
        else:
            value = verify_binding(repo, args.binding.resolve())
        print(json.dumps({"outcome": "pass", "schema": value["schema"]}, sort_keys=True))
        return 0
    except (EvidenceError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"candidate evidence failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
