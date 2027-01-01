"""Fail-closed, lossless cleanup of redundant durable-session PCM.

The v2 recorder deliberately keeps ``mic.pcm``/``system.pcm`` after Stop so
post-session recovery always has a simple canonical source.  Once every job is
terminal those files duplicate the sample payload already present in the
lossless WAV artifacts.  This module proves that duplication byte for byte
before making a source eligible for removal.

Cleanup is user-initiated only.  The Settings path first calls
:func:`inspect_archive`, retains its digest-bound plan, and then passes that
exact digest and session count to :func:`apply_verified_archive_cleanup` after
an explicit confirmation.  Every session is inspected again immediately
before any unlink, so a stale preview, symlink substitution, changed audio, or
resumed post-job fails closed.  This is only lossless deduplication; no
external or unbundled lossy codec is accepted here.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable


SCHEMA_VERSION = 1
SESSION_SAMPLE_RATE = 16_000
SESSION_CHANNELS = ("mic", "system")
SAFE_JOB_STATES = frozenset({"complete", "disabled"})
MARKER_NAME = "storage-compaction.json"
_COMPARE_FRAMES = SESSION_SAMPLE_RATE
ARCHIVE_MAX_ROOTS = 16
ARCHIVE_MAX_ROOT_ENTRIES = 100_000
ARCHIVE_MAX_SESSIONS = 10_000
SESSION_MAX_ENTRIES = 25_000
SESSION_JSON_MAX_BYTES = 1024 * 1024
SESSION_PCM_MAX_ENTRIES = 64
SESSION_STATE_MAX_TOP_LEVEL_ENTRIES = 256
SESSION_STATE_MAX_COLLECTION_ENTRIES = 1024


class CompactionRefused(RuntimeError):
    """The requested mutation did not match a current verified plan."""


class CompactionCancelled(RuntimeError):
    """A read/apply yielded to a newly requested live capture."""


@dataclass(frozen=True)
class ReplacementProof:
    channel: str
    source: str
    replacement: str
    samples: int
    source_bytes: int
    replacement_bytes: int
    pcm_sha256: str


@dataclass
class CompactionReport:
    session_dir: str
    session_id: str | None = None
    state_sha256: str | None = None
    proofs: list[ReplacementProof] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    already_compacted_channels: list[str] = field(default_factory=list)
    plan_digest: str | None = None

    @property
    def ready(self) -> bool:
        return bool(self.proofs) and not self.blockers

    @property
    def reclaimable_bytes(self) -> int:
        return sum(proof.source_bytes for proof in self.proofs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "session_dir": self.session_dir,
            "session_id": self.session_id,
            "ready": self.ready,
            "reclaimable_bytes": self.reclaimable_bytes,
            "already_compacted_channels": list(self.already_compacted_channels),
            "proofs": [asdict(proof) for proof in self.proofs],
            "blockers": list(self.blockers),
            "plan_digest": self.plan_digest,
        }


@dataclass
class ArchiveCompactionReport:
    """One complete, read-only enumeration of server-owned session roots."""

    roots: tuple[str, ...]
    reports: list[CompactionReport] = field(default_factory=list)
    inventory: list[CompactionReport] = field(default_factory=list, repr=False)
    blockers: list[str] = field(default_factory=list)
    scanned_session_count: int = 0
    ineligible_session_count: int = 0
    plan_digest: str | None = None

    @property
    def ready(self) -> bool:
        return bool(self.reports) and not self.blockers

    @property
    def session_count(self) -> int:
        return len(self.reports)

    @property
    def reclaimable_bytes(self) -> int:
        return sum(report.reclaimable_bytes for report in self.reports)

    def to_public_dict(self) -> dict[str, Any]:
        """Return UI-safe totals without exposing absolute local paths."""
        return {
            "schema_version": SCHEMA_VERSION,
            "ready": self.ready,
            "session_count": self.session_count,
            "reclaimable_bytes": self.reclaimable_bytes,
            "scanned_session_count": self.scanned_session_count,
            "ineligible_session_count": self.ineligible_session_count,
        }


def _check_cancelled(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise CompactionCancelled("storage inspection yielded to live capture")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _regular_file(path: Path) -> tuple[bool, os.stat_result | None]:
    try:
        info = path.lstat()
    except OSError:
        return False, None
    return stat.S_ISREG(info.st_mode), info


def _unchanged(before: os.stat_result, after: os.stat_result) -> bool:
    return (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    ) == (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    )


def _compare_pcm_to_wav(
    channel: str,
    pcm_path: Path,
    wav_path: Path,
    expected_samples: int,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[ReplacementProof | None, str | None]:
    _check_cancelled(cancelled)
    pcm_regular, pcm_before = _regular_file(pcm_path)
    wav_regular, wav_before = _regular_file(wav_path)
    if not pcm_regular or pcm_before is None:
        return None, f"{channel}: PCM is missing, unreadable, or not a regular file"
    if not wav_regular or wav_before is None:
        return None, f"{channel}: lossless replacement is missing or not a regular file"
    if pcm_before.st_size <= 0 or pcm_before.st_size % 2:
        return None, f"{channel}: PCM byte length is not non-empty int16 audio"
    pcm_samples = pcm_before.st_size // 2
    if pcm_samples != expected_samples:
        return None, (
            f"{channel}: PCM has {pcm_samples} samples but session.json records "
            f"{expected_samples}"
        )

    digest = hashlib.sha256()
    try:
        with pcm_path.open("rb") as source, wave.open(str(wav_path), "rb") as replacement:
            if replacement.getnchannels() != 1:
                return None, f"{channel}: replacement WAV is not mono"
            if replacement.getsampwidth() != 2:
                return None, f"{channel}: replacement WAV is not signed 16-bit PCM"
            if replacement.getframerate() != SESSION_SAMPLE_RATE:
                return None, f"{channel}: replacement WAV is not 16 kHz"
            if replacement.getcomptype() != "NONE":
                return None, f"{channel}: replacement WAV is compressed"
            if replacement.getnframes() != pcm_samples:
                return None, (
                    f"{channel}: replacement WAV has {replacement.getnframes()} frames, "
                    f"expected {pcm_samples}"
                )

            while True:
                _check_cancelled(cancelled)
                source_block = source.read(_COMPARE_FRAMES * 2)
                replacement_block = replacement.readframes(_COMPARE_FRAMES)
                if source_block != replacement_block:
                    return None, f"{channel}: WAV samples differ from canonical PCM"
                if not source_block:
                    break
                digest.update(source_block)
    except (OSError, EOFError, wave.Error) as error:
        return None, f"{channel}: replacement verification failed: {error}"

    _check_cancelled(cancelled)
    try:
        pcm_after = pcm_path.lstat()
        wav_after = wav_path.lstat()
    except OSError:
        return None, f"{channel}: source or replacement changed during verification"
    if not _unchanged(pcm_before, pcm_after) or not _unchanged(wav_before, wav_after):
        return None, f"{channel}: source or replacement changed during verification"

    return ReplacementProof(
        channel=channel,
        source=pcm_path.name,
        replacement=wav_path.name,
        samples=pcm_samples,
        source_bytes=pcm_before.st_size,
        replacement_bytes=wav_before.st_size,
        pcm_sha256=digest.hexdigest(),
    ), None


def _validate_compacted_wav(
    channel: str, wav_path: Path, expected_samples: int,
    cancelled: Callable[[], bool] | None = None,
) -> str | None:
    _check_cancelled(cancelled)
    regular, before = _regular_file(wav_path)
    if not regular or before is None:
        return f"{channel}: lossless replacement is missing or not a regular file"
    _check_cancelled(cancelled)
    try:
        with wave.open(str(wav_path), "rb") as replacement:
            if (replacement.getnchannels() != 1
                    or replacement.getsampwidth() != 2
                    or replacement.getframerate() != SESSION_SAMPLE_RATE
                    or replacement.getcomptype() != "NONE"):
                return f"{channel}: compacted WAV has an invalid audio format"
            if replacement.getnframes() != expected_samples:
                return (
                    f"{channel}: compacted WAV has {replacement.getnframes()} frames, "
                    f"expected {expected_samples}"
                )
    except (OSError, EOFError, wave.Error) as error:
        return f"{channel}: compacted WAV validation failed: {error}"
    try:
        after = wav_path.lstat()
    except OSError:
        return f"{channel}: compacted WAV changed during validation"
    if not _unchanged(before, after):
        return f"{channel}: compacted WAV changed during validation"
    return None


def _validate_terminal_state(state: Any, report: CompactionReport) -> dict[str, int]:
    if not isinstance(state, dict):
        report.blockers.append("session.json is not an object")
        return {}
    if len(state) > SESSION_STATE_MAX_TOP_LEVEL_ENTRIES:
        report.blockers.append("session.json has too many top-level entries")
        return {}
    if state.get("schema_version") != 2:
        report.blockers.append("only durable session schema 2 is eligible")
    session_id = state.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        report.blockers.append("session.json has no valid session_id")
    else:
        report.session_id = session_id
    if state.get("lifecycle_state") != "complete":
        report.blockers.append("session lifecycle is not complete")
    if state.get("recoverable_work") != []:
        report.blockers.append("session still has recoverable work")

    post_jobs = state.get("post_jobs")
    if not isinstance(post_jobs, dict) or "diarization" not in post_jobs:
        report.blockers.append("post-job ledger does not prove diarization is terminal")
    elif len(post_jobs) > SESSION_STATE_MAX_COLLECTION_ENTRIES:
        report.blockers.append("post-job ledger has too many entries")
    elif any(status not in SAFE_JOB_STATES for status in post_jobs.values()):
        report.blockers.append("one or more post-session jobs are not terminal")

    artifacts = state.get("artifact_status")
    if not isinstance(artifacts, dict) or not artifacts:
        report.blockers.append("artifact ledger is missing")
    elif len(artifacts) > SESSION_STATE_MAX_COLLECTION_ENTRIES:
        report.blockers.append("artifact ledger has too many entries")
    else:
        for name, entry in artifacts.items():
            if not isinstance(entry, dict) or entry.get("status") not in SAFE_JOB_STATES:
                report.blockers.append(f"artifact {name} is not terminal")
                continue
            expected = entry.get("expected")
            completed = entry.get("completed")
            if (
                entry.get("status") == "complete"
                and (not isinstance(expected, int) or isinstance(expected, bool)
                     or not isinstance(completed, int) or isinstance(completed, bool)
                     or completed < expected)
            ):
                report.blockers.append(f"artifact {name} is incompletely counted")

    for key in ("capture_faults", "processing_faults"):
        if state.get(key):
            report.blockers.append(f"session records {key.replace('_', ' ')}")
    if state.get("audio_write_error"):
        report.blockers.append("session records an audio write error")
    outstanding = state.get("outstanding_work")
    if isinstance(outstanding, dict) and any(
        isinstance(outstanding.get(key), int) and outstanding[key] > 0
        for key in ("pending_final_jobs", "admitted_mt_jobs", "total")
    ):
        report.blockers.append("session record still reports outstanding work")

    counts = state.get("channel_sample_counts")
    if not isinstance(counts, dict):
        report.blockers.append("channel sample counts are missing")
        return {}
    if len(counts) > SESSION_STATE_MAX_COLLECTION_ENTRIES:
        report.blockers.append("channel sample counts have too many entries")
        return {}
    parsed: dict[str, int] = {}
    for channel in SESSION_CHANNELS:
        value = counts.get(channel, 0)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            report.blockers.append(f"invalid {channel} sample count")
        elif value > 0:
            parsed[channel] = value
    if not parsed:
        report.blockers.append("session records no captured audio")
    return parsed


def _plan_digest(report: CompactionReport) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "session_id": report.session_id,
        "state_sha256": report.state_sha256,
        "proofs": [asdict(proof) for proof in report.proofs],
    }
    return _sha256_bytes(json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8"))


def inspect_session(
    session_dir: str | os.PathLike[str], *,
    active_session_id: str | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> CompactionReport:
    """Return a read-only proof report for one durable session.

    ``ready`` means every currently present channel PCM is an exact duplicate
    of the correct lossless WAV and all recovery work is terminal.  It does
    not delete or rewrite anything.
    """
    _check_cancelled(cancelled)
    directory = Path(session_dir)
    report = CompactionReport(session_dir=str(directory.absolute()))
    try:
        directory_info = directory.lstat()
    except OSError as error:
        report.blockers.append(f"session directory is unavailable: {error}")
        return report
    if not stat.S_ISDIR(directory_info.st_mode) or directory.is_symlink():
        report.blockers.append("session path is not a real directory")
        return report

    state_path = directory / "session.json"
    regular, state_before = _regular_file(state_path)
    if not regular or state_before is None:
        report.blockers.append("session.json is missing or not a regular file")
        return report
    if state_before.st_size > SESSION_JSON_MAX_BYTES:
        report.blockers.append("session.json exceeds the bounded size limit")
        return report
    try:
        with state_path.open("rb") as source:
            state_bytes = source.read(SESSION_JSON_MAX_BYTES + 1)
        if len(state_bytes) > SESSION_JSON_MAX_BYTES:
            report.blockers.append("session.json exceeds the bounded size limit")
            return report
        state = json.loads(state_bytes)
    except (OSError, RecursionError, UnicodeError, ValueError) as error:
        report.blockers.append(f"session.json cannot be read: {error}")
        return report
    try:
        state_after = state_path.lstat()
    except OSError:
        report.blockers.append("session.json changed during inspection")
        return report
    if not _unchanged(state_before, state_after):
        report.blockers.append("session.json changed during inspection")
        return report
    report.state_sha256 = _sha256_bytes(state_bytes)

    expected_channels = _validate_terminal_state(state, report)
    if active_session_id is not None and report.session_id == active_session_id:
        report.blockers.append("session is currently active")
    if report.session_id and directory.name != report.session_id:
        report.blockers.append("session directory name does not match session_id")

    try:
        pcm_names = []
        with os.scandir(directory) as listing:
            entry_count = 0
            for entry in listing:
                entry_count += 1
                if entry_count > SESSION_MAX_ENTRIES:
                    report.blockers.append(
                        "session inventory exceeds the bounded entry limit"
                    )
                    return report
                if entry.name.endswith(".pcm"):
                    if len(pcm_names) >= SESSION_PCM_MAX_ENTRIES:
                        report.blockers.append(
                            "PCM inventory exceeds the bounded entry limit"
                        )
                        return report
                    pcm_names.append(entry.name)
        pcm_names.sort()
    except OSError as error:
        report.blockers.append(f"PCM inventory failed: {error}")
        return report
    unexpected = [name for name in pcm_names
                  if name not in {f"{channel}.pcm" for channel in SESSION_CHANNELS}]
    if unexpected:
        report.blockers.append("unexpected PCM artifacts are present: " + ", ".join(unexpected))
    unrecorded = [
        name for name in pcm_names
        if name.removesuffix(".pcm") not in expected_channels
    ]
    if unrecorded:
        report.blockers.append(
            "PCM artifacts disagree with session channel counts: " + ", ".join(unrecorded)
        )

    is_dual = len(expected_channels) > 1
    for channel, expected_samples in expected_channels.items():
        _check_cancelled(cancelled)
        pcm_path = directory / f"{channel}.pcm"
        replacement = directory / (
            f"{channel}.wav" if is_dual else "audio.wav"
        )
        try:
            pcm_path.lstat()
            pcm_present = True
        except OSError:
            pcm_present = False
        if not pcm_present:
            blocker = _validate_compacted_wav(
                channel, replacement, expected_samples, cancelled)
            if blocker is None:
                report.already_compacted_channels.append(channel)
            else:
                report.blockers.append(blocker)
            continue
        proof, blocker = _compare_pcm_to_wav(
            channel, pcm_path, replacement, expected_samples, cancelled)
        if blocker:
            report.blockers.append(blocker)
        elif proof:
            report.proofs.append(proof)

    report.plan_digest = _plan_digest(report)
    return report


def _archive_plan_digest(report: ArchiveCompactionReport) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "roots": list(report.roots),
        # Bind the complete immediate session inventory, not only eligible
        # rows. A new/ineligible/live directory appearing after Preview is
        # still archive drift and must invalidate the user's consent.
        "inventory": [
            {
                "session_dir": item.session_dir,
                "session_id": item.session_id,
                "plan_digest": item.plan_digest,
                "state_sha256": item.state_sha256,
                "ready": item.ready,
                "reclaimable_bytes": item.reclaimable_bytes,
                "blockers": item.blockers,
            }
            for item in report.inventory
        ],
    }
    return _sha256_bytes(json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8"))


def inspect_archive(
    session_roots: Iterable[str | os.PathLike[str]], *,
    active_session_id: str | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> ArchiveCompactionReport:
    """Build one exact cleanup plan from server-owned archive roots.

    Roots and their immediate session directories are inventoried without
    following symlinks.  A root/inventory error makes the whole scan
    incomplete and therefore ineligible for apply; an ordinary old-format or
    non-terminal session is counted as ineligible and left untouched.
    """
    normalized: list[str] = []
    raw_root_count = 0
    for raw_root in session_roots:
        raw_root_count += 1
        if raw_root_count > ARCHIVE_MAX_ROOTS:
            report = ArchiveCompactionReport(roots=tuple(normalized))
            report.blockers.append("archive root count exceeds the bounded limit")
            report.plan_digest = _archive_plan_digest(report)
            return report
        absolute = os.path.abspath(os.fspath(raw_root))
        if absolute not in normalized:
            normalized.append(absolute)
    report = ArchiveCompactionReport(roots=tuple(normalized))
    root_entry_count = 0

    for root_name in report.roots:
        _check_cancelled(cancelled)
        root = Path(root_name)
        try:
            root_info = root.lstat()
        except FileNotFoundError:
            continue
        except OSError as error:
            report.blockers.append(f"session root is unavailable: {error}")
            continue
        if not stat.S_ISDIR(root_info.st_mode) or stat.S_ISLNK(root_info.st_mode):
            report.blockers.append("session root is not a real directory")
            continue
        try:
            with os.scandir(root) as listing:
                entries = []
                for entry in listing:
                    root_entry_count += 1
                    if root_entry_count > ARCHIVE_MAX_ROOT_ENTRIES:
                        report.blockers.append(
                            "archive inventory exceeds the bounded entry limit"
                        )
                        report.plan_digest = _archive_plan_digest(report)
                        return report
                    entries.append(entry)
            entries.sort(key=lambda entry: entry.name)
        except OSError as error:
            report.blockers.append(f"session root inventory failed: {error}")
            continue

        for entry in entries:
            _check_cancelled(cancelled)
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError as error:
                report.blockers.append(
                    f"session inventory entry is unavailable: {error}")
                continue
            if stat.S_ISLNK(info.st_mode):
                # Never treat a link as a harmless ineligible row: a link
                # appearing after Preview is exactly the substitution the
                # apply boundary must fail closed on.
                report.blockers.append("session inventory contains a symlink")
                continue
            if not stat.S_ISDIR(info.st_mode):
                continue
            if report.scanned_session_count >= ARCHIVE_MAX_SESSIONS:
                report.blockers.append(
                    "archive session count exceeds the bounded limit"
                )
                report.plan_digest = _archive_plan_digest(report)
                return report
            report.scanned_session_count += 1
            item = inspect_session(
                entry.path,
                active_session_id=active_session_id,
                cancelled=cancelled,
            )
            report.inventory.append(item)
            if item.ready:
                report.reports.append(item)
            else:
                report.ineligible_session_count += 1

    report.inventory.sort(key=lambda item: item.session_dir)
    report.reports.sort(key=lambda item: item.session_dir)
    report.plan_digest = _archive_plan_digest(report)
    return report


def _fsync_directory(directory: Path) -> None:
    if os.name == "nt":  # no directory handle flush through os.open
        return
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    descriptor_open = True
    try:
        if os.name != "nt":  # inherits the session folder's access list
            os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            descriptor_open = False
            json.dump(payload, output, ensure_ascii=False, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
    except Exception:
        if descriptor_open:
            os.close(descriptor)
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    os.replace(temporary, path)
    _fsync_directory(path.parent)


def apply_verified_pcm_cleanup(
    session_dir: str | os.PathLike[str],
    *,
    expected_plan_digest: str,
    active_session_id: str | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Remove only PCM covered by a fresh, exact replacement proof.

    This is intentionally not a convenience API: an explicit digest from a
    prior :func:`inspect_session` call is mandatory.
    """
    _check_cancelled(cancelled)
    if not expected_plan_digest:
        raise CompactionRefused("an explicit inspected plan digest is required")
    report = inspect_session(
        session_dir,
        active_session_id=active_session_id,
        cancelled=cancelled,
    )
    if not report.ready:
        raise CompactionRefused("session is not eligible: " + "; ".join(report.blockers))
    if report.plan_digest != expected_plan_digest:
        raise CompactionRefused("compaction plan changed; inspect the session again")

    directory = Path(session_dir)
    marker_path = directory / MARKER_NAME
    try:
        marker_info = marker_path.lstat()
    except OSError:
        marker_info = None
    if marker_info is not None and not stat.S_ISREG(marker_info.st_mode):
        raise CompactionRefused("compaction marker path is not a regular file")

    # Validate every source/replacement pair before the first marker write or
    # unlink. Per-file checks remain below to narrow each unlink's race window,
    # but a bad later channel must not partially compact an earlier channel.
    for proof in report.proofs:
        _check_cancelled(cancelled)
        current, blocker = _compare_pcm_to_wav(
            proof.channel,
            directory / proof.source,
            directory / proof.replacement,
            proof.samples,
            cancelled,
        )
        if blocker or current != proof:
            raise CompactionRefused(f"{proof.source} changed after verification")
    _check_cancelled(cancelled)
    prepared = {
        "schema_version": SCHEMA_VERSION,
        "status": "prepared",
        "session_id": report.session_id,
        "plan_digest": report.plan_digest,
        "reclaimable_bytes": report.reclaimable_bytes,
        "proofs": [asdict(proof) for proof in report.proofs],
    }
    _atomic_write_json(marker_path, prepared)

    removed: list[str] = []
    try:
        for proof in report.proofs:
            _check_cancelled(cancelled)
            source = directory / proof.source
            replacement = directory / proof.replacement
            current, blocker = _compare_pcm_to_wav(
                proof.channel, source, replacement, proof.samples, cancelled)
            if blocker or current != proof:
                raise CompactionRefused(f"{proof.source} changed after verification")
            _check_cancelled(cancelled)
            source.unlink()
            removed.append(proof.source)
            _fsync_directory(directory)
    except Exception:
        # The prepared marker is intentionally retained.  Each removed PCM
        # already had an exact lossless replacement; the marker makes an
        # interrupted multi-channel cleanup auditable on the next launch.
        raise

    completed = dict(prepared)
    completed["status"] = "complete"
    completed["removed"] = removed
    _atomic_write_json(marker_path, completed)
    return {
        "session_id": report.session_id,
        "removed": removed,
        "reclaimed_bytes": report.reclaimable_bytes,
        "marker": MARKER_NAME,
        "plan_digest": report.plan_digest,
    }


def apply_verified_archive_cleanup(
    session_roots: Iterable[str | os.PathLike[str]],
    *,
    expected_plan_digest: str,
    expected_session_count: int,
    active_session_id: str | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Apply one previously inspected archive plan, and nothing else.

    The full root inventory is rebuilt before the first mutation.  Each
    session then passes its own second digest-bound inspection immediately
    before unlink, so membership drift is refused before any cleanup and
    per-session content drift is refused at the final boundary.
    """
    if not isinstance(expected_plan_digest, str) or not expected_plan_digest:
        raise CompactionRefused("an explicit archive plan digest is required")
    if (
        not isinstance(expected_session_count, int)
        or isinstance(expected_session_count, bool)
        or expected_session_count <= 0
    ):
        raise CompactionRefused("an explicit positive session count is required")

    report = inspect_archive(
        session_roots,
        active_session_id=active_session_id,
        cancelled=cancelled,
    )
    if report.blockers:
        raise CompactionRefused(
            "archive inventory is unsafe or incomplete; review it again")
    if report.session_count != expected_session_count:
        raise CompactionRefused(
            "archive session count changed; review reclaimable space again")
    if report.plan_digest != expected_plan_digest:
        raise CompactionRefused(
            "archive compaction plan changed; review reclaimable space again")

    results: list[dict[str, Any]] = []
    for session in report.reports:
        _check_cancelled(cancelled)
        results.append(apply_verified_pcm_cleanup(
            session.session_dir,
            expected_plan_digest=session.plan_digest or "",
            active_session_id=active_session_id,
            cancelled=cancelled,
        ))
    return {
        "session_count": len(results),
        "reclaimed_bytes": sum(item["reclaimed_bytes"] for item in results),
        "removed_file_count": sum(len(item["removed"]) for item in results),
    }
