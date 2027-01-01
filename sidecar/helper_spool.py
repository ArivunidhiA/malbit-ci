"""Read-only validation and reconstruction for native helper audio spools.

The native macOS capture helpers write one immutable epoch as three sibling
artifacts under ``<session>/helper-spool``::

    mic-epoch-7.pcm
    mic-epoch-7.pcm.frames
    mic-epoch-7.pcm.ledger.json     # optional after an unclean exit

The original compatibility API at the bottom of this module returns rebuilt
bytes for small diagnostic callers.  Stop/recovery uses the streaming API:
it validates indexes and digests with bounded buffers, describes a source as
file ranges, and only permits redundant-spool cleanup after a separately
verified canonical publication.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import struct
import uuid
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Mapping

if TYPE_CHECKING:
    from capture_hwm import CaptureAlignment


SAMPLE_RATE = 16_000
CHANNELS = 1
SAMPLE_BYTES = 2
INDEX_MAGIC = b"MSF1"
INDEX_VERSION = 1
INDEX_RECORD_SIZE = 48
_INDEX = struct.Struct("<4sHHQQQIIQ")
_MIN_NATIVE_SAMPLE_RATE = 8_000
_MAX_NATIVE_SAMPLE_RATE = 384_000
_MAX_FRAME_SAMPLES = 16_000
_STREAM_CHUNK_BYTES = 1024 * 1024
_MAX_LEDGER_BYTES = 4 * 1024 * 1024
# Match the native send queue's bounded two seconds of PCM. Larger tails
# remain recoverable helper evidence and are never partly admitted here.
# Bound the authenticated suffix to 30 seconds of canonical 16 kHz PCM.
_MAX_SQLITE_HWM_SUFFIX_BYTES = 30 * SAMPLE_RATE * SAMPLE_BYTES
# Bound additional startup hashing to 64 MiB of PCM and its fixed-size index.
# Longer recordings retain the helper files for explicit recovery.
_MAX_SQLITE_HWM_PROOF_BYTES = 64 * 1024 * 1024
# Both ordinary macOS PCMFrameBatchers emit 40 ms, with a short final flush.
_SQLITE_HWM_HELPER_FRAME_SAMPLES = SAMPLE_RATE * 40 // 1_000
RECONCILIATION_COHORT_NAME = "reconciliation-cohort.json"
_RECONCILIATION_COHORT_SCHEMA = 2
_RECONCILIATION_MARKER_SCHEMA = 2
_RECONCILIATION_KIND = "helper_spool_reconciliation_cohort"
_SOURCE_NAMES = {"mic", "system"}


# Signal-aware evidence gate (WP-C1 Part D; MASTER_CHECKLIST_2026-08-06.md
# item 106). Wire-level accounting alone -- dropped_chunks/gap_events/
# coverage_ratio, all computed from validated_v3_frame.frame_count *before*
# AudioTimeline.align() ever runs (see audio_protocol.py) -- cannot see
# padding or dropping that align() injects downstream. That blind spot is
# exactly why the 17 Aug 2026 corrupted session's raw helper-spool evidence
# was deleted as "clean" before it could ever be replayed to root-cause the
# incident: cleanup_verified_helper_spools() below only ever saw wire-level
# counters. Before removing redundant spool evidence, this module now also
# consults this session's own capture_align_trace.jsonl (written by
# AudioTimeline.align() -- see audio_protocol.py's ``trace_path`` -- when a
# caller enables it; the file lives at ``<session-dir>/capture_align_trace
# .jsonl``, i.e. one directory above the helper-spool directory this module
# already operates on). See docs/plans/2026-08-17/01-capture-integrity.md
# WP-C1 Part D and WP-C2 for the full design; this is a minimal, additive
# gate ahead of WP-C2's own full signal-aware coverage accounting.
_CAPTURE_ALIGN_TRACE_FILENAME = "capture_align_trace.jsonl"
# "Small threshold" per item 106: larger than the padding a single isolated
# deadband-exceeding frame would plausibly contribute under ordinary jitter
# (one transport handoff is ~640 samples/40 ms; WP-C1's own deadband already
# absorbs 480 samples/30 ms of that before align() ever counts it as a pad),
# small relative to the tens of thousands of samples of cumulative padding a
# genuinely-corrupted session shows (the 17 Aug session was 33.9%-59.4% zero
# content over a 9-minute meeting). Any drop_samples > 0 always blocks,
# unconditionally -- see _require_clean_capture_align_trace -- since a
# correctly-configured post-fix align() should never produce one at all.
CAPTURE_CLEANUP_MAX_PAD_SAMPLES = max(
    0, 1600)


class HelperSpoolError(ValueError):
    """The requested artifact path or identity is unsafe or invalid."""


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


@dataclass(frozen=True)
class HelperSpoolFrame:
    """One fixed-size frame-index record and the PCM bytes it can prove."""

    record_index: int
    start_sample: int
    capture_time_100ns: int
    native_sample_rate: int
    frame_count: int
    pcm_offset: int
    pcm: bytes
    complete: bool

    @property
    def byte_count(self) -> int:
        return self.frame_count * SAMPLE_BYTES

    @property
    def end_sample(self) -> int:
        return self.start_sample + self.frame_count


@dataclass(frozen=True)
class HelperSpoolEpoch:
    """Validated, immutable evidence for one helper process epoch."""

    session_id: str
    source: str
    stream_epoch: int
    pcm_path: Path
    index_path: Path
    ledger_path: Path
    frames: tuple[HelperSpoolFrame, ...]
    pcm: bytes
    sha256: str
    ledger: Mapping[str, Any] | None
    degraded_reasons: tuple[str, ...]
    publication_blockers: tuple[str, ...]
    observations: tuple[str, ...]

    @property
    def complete(self) -> bool:
        """Whether the indexed PCM has exact coverage safe for publication."""

        return not self.publication_blockers

    @property
    def clean(self) -> bool:
        """Whether both coverage and clean-seal evidence are fault-free."""

        return not self.degraded_reasons

    @property
    def sample_count(self) -> int:
        return len(self.pcm) // SAMPLE_BYTES

    @property
    def indexed_sample_count(self) -> int:
        return sum(frame.frame_count for frame in self.frames if frame.complete)

    @property
    def transport_recovery_required(self) -> bool:
        return "transport_recovery_required" in self.observations


@dataclass(frozen=True)
class HelperSpoolReconstruction:
    """Deterministic in-memory reconstruction for a single source."""

    session_id: str
    source: str
    stream_epochs: tuple[int, ...]
    origin_capture_time_100ns: int | None
    pcm: bytes
    sample_count: int
    complete: bool
    degraded_reasons: tuple[str, ...]
    publication_blockers: tuple[str, ...]
    observations: tuple[str, ...]


@dataclass(frozen=True)
class RegularFileIdentity:
    """Identity used to reject artifact swaps between validation and copy."""

    device: int
    inode: int
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class HelperSpoolEpochInspection:
    """Bounded-memory validation result for one immutable helper epoch."""

    session_id: str
    source: str
    stream_epoch: int
    pcm_path: Path
    index_path: Path
    ledger_path: Path
    pcm_identity: RegularFileIdentity
    index_identity: RegularFileIdentity | None
    ledger_identity: RegularFileIdentity | None
    pcm_byte_count: int
    frame_count: int
    indexed_sample_count: int
    first_capture_time_100ns: int | None
    last_capture_time_100ns: int | None
    sha256: str
    index_sha256: str | None
    ledger_sha256: str | None
    ledger: Mapping[str, Any] | None
    degraded_reasons: tuple[str, ...]
    publication_blockers: tuple[str, ...]
    observations: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return not self.publication_blockers

    @property
    def clean(self) -> bool:
        return not self.degraded_reasons

    @property
    def sample_count(self) -> int:
        return self.pcm_byte_count // SAMPLE_BYTES


@dataclass(frozen=True)
class HelperSpoolSegment:
    """One zero-fill or immutable file range in a reconstructed source."""

    path: Path | None
    identity: RegularFileIdentity | None
    offset: int
    byte_count: int


@dataclass(frozen=True)
class HelperSpoolSourcePlan:
    """Bounded reconstruction plan; payload bytes remain on disk."""

    session_id: str
    source: str
    stream_epochs: tuple[int, ...]
    origin_capture_time_100ns: int | None
    epochs: tuple[HelperSpoolEpochInspection, ...]
    segments: tuple[HelperSpoolSegment, ...]
    sample_count: int
    complete: bool
    degraded_reasons: tuple[str, ...]
    publication_blockers: tuple[str, ...]
    observations: tuple[str, ...]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _capture_ticks_to_samples(delta_100ns: int) -> int:
    """Round a non-negative capture-clock delta exactly, ties to even."""

    numerator = delta_100ns * SAMPLE_RATE
    quotient, remainder = divmod(numerator, 10_000_000)
    doubled = remainder * 2
    if doubled > 10_000_000 or (doubled == 10_000_000 and quotient % 2):
        quotient += 1
    return quotient


def _publication_blockers(reasons: Iterable[str]) -> tuple[str, ...]:
    """Separate unclean-exit evidence from evidence of incomplete bytes."""

    non_blocking = {"ledger_missing", "ledger_unclean_eos"}
    return _unique(reason for reason in reasons if reason not in non_blocking)


def _validate_network_ack_anomalies(
    ledger: Mapping[str, Any],
    reasons: list[str],
    observations: list[str],
) -> None:
    """Validate additive helper-ledger evidence for skipped/noncanonical acks.

    Older ledgers predate this field and are equivalent to an empty list. A
    valid non-empty list is recoverable helper-spool evidence, not a reason to
    discard bytes; it forces transport reconciliation and must never coexist
    with a truthful ``clean_eos`` claim.
    """

    anomalies = ledger.get("network_ack_anomalies", [])
    if not isinstance(anomalies, list):
        reasons.append("ledger_network_ack_anomalies_invalid")
        return
    allowed_dispositions = {
        "canonical", "stale_session_drop", "stale_epoch_drop",
    }
    required = {
        "expected_sequence", "observed_sequence", "prior_sample_end",
        "observed_sample_end", "disposition",
    }
    for index, anomaly in enumerate(anomalies):
        if not isinstance(anomaly, dict) or set(anomaly) != required:
            reasons.append(f"ledger_network_ack_anomaly_{index}:invalid")
            continue
        expected = anomaly["expected_sequence"]
        observed = anomaly["observed_sequence"]
        prior_end = anomaly["prior_sample_end"]
        observed_end = anomaly["observed_sample_end"]
        disposition = anomaly["disposition"]
        if not all(
            _is_int(value) and value >= 0
            for value in (expected, observed, prior_end, observed_end)
        ):
            reasons.append(f"ledger_network_ack_anomaly_{index}:invalid_counts")
            continue
        if observed < expected or observed_end < prior_end:
            reasons.append(f"ledger_network_ack_anomaly_{index}:regression")
        if type(disposition) is not str or disposition not in allowed_dispositions:
            reasons.append(f"ledger_network_ack_anomaly_{index}:invalid_disposition")
        if observed == expected and disposition == "canonical":
            reasons.append(f"ledger_network_ack_anomaly_{index}:not_an_anomaly")
    if anomalies:
        observations.append("transport_recovery_required")
        if ledger.get("clean_eos") is True:
            reasons.append("ledger_clean_eos_ack_anomalies")


def _require_safe_directory(path: Path, label: str) -> None:
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise HelperSpoolError(f"{label} is unavailable: {exc}") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise HelperSpoolError(f"{label} must be a real directory")


def _read_regular(path: Path, label: str, *, optional: bool = False) -> bytes | None:
    """Read a stable regular file without following its final symlink."""

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        if optional:
            return None
        raise HelperSpoolError(f"{label} is missing") from None
    except (ValueError, UnicodeError, TypeError) as exc:
        raise HelperSpoolError(
            f"{label} has an invalid filesystem path") from exc
    except OSError as exc:
        raise HelperSpoolError(f"{label} cannot be opened safely: {exc}") from exc

    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise HelperSpoolError(f"{label} must be a regular file")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
        if (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise HelperSpoolError(f"{label} changed while it was being read")
        body = b"".join(chunks)
        if len(body) != after.st_size:
            raise HelperSpoolError(f"{label} changed size while it was being read")
        return body
    finally:
        os.close(descriptor)


def _validate_request(
    pcm_path: str | os.PathLike[str],
    *,
    session_id: str,
    source: str,
    stream_epoch: int,
) -> tuple[Path, Path, Path]:
    try:
        uuid.UUID(session_id)
    except (ValueError, AttributeError, TypeError) as exc:
        raise HelperSpoolError("session_id must be a UUID") from exc
    if source not in {"mic", "system"}:
        raise HelperSpoolError("source must be 'mic' or 'system'")
    if not _is_int(stream_epoch) or stream_epoch < 0:
        raise HelperSpoolError("stream_epoch must be a non-negative integer")

    supplied = Path(pcm_path)
    if not supplied.is_absolute():
        raise HelperSpoolError("helper spool path must be absolute")
    path = Path(os.path.abspath(os.fspath(supplied)))
    expected_name = f"{source}-epoch-{stream_epoch}.pcm"
    if path.name != expected_name:
        raise HelperSpoolError("helper spool filename does not match source/epoch")
    if path.parent.name != "helper-spool" or path.parent.parent.name != session_id:
        raise HelperSpoolError("helper spool path is not confined to the requested session")

    _require_safe_directory(path.parent.parent, "session directory")
    _require_safe_directory(path.parent, "helper-spool directory")
    return path, Path(f"{path}.frames"), Path(f"{path}.ledger.json")


def _identity(info: os.stat_result) -> RegularFileIdentity:
    return RegularFileIdentity(
        device=info.st_dev,
        inode=info.st_ino,
        size=info.st_size,
        mtime_ns=info.st_mtime_ns,
    )


def _open_regular_descriptor(
    path: Path,
    label: str,
    *,
    optional: bool = False,
    directory_fd: int | None = None,
) -> tuple[int, RegularFileIdentity] | None:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags, dir_fd=directory_fd)
    except FileNotFoundError:
        if optional:
            return None
        raise HelperSpoolError(f"{label} is missing") from None
    except (ValueError, UnicodeError, TypeError) as exc:
        raise HelperSpoolError(
            f"{label} has an invalid filesystem path") from exc
    except OSError as exc:
        raise HelperSpoolError(f"{label} cannot be opened safely: {exc}") from exc
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise HelperSpoolError(f"{label} must be a regular file")
        return descriptor, _identity(info)
    except Exception:
        os.close(descriptor)
        raise


def _require_unchanged(
    descriptor: int,
    before: RegularFileIdentity,
    label: str,
) -> None:
    if _identity(os.fstat(descriptor)) != before:
        raise HelperSpoolError(f"{label} changed while it was being read")


def _hash_regular_stream(
    path: Path,
    label: str,
    *,
    expected: RegularFileIdentity | None = None,
) -> tuple[RegularFileIdentity, str]:
    opened = _open_regular_descriptor(path, label)
    assert opened is not None
    descriptor, before = opened
    try:
        if expected is not None and before != expected:
            raise HelperSpoolError(f"{label} changed after validation")
        digest = hashlib.sha256()
        consumed = 0
        while True:
            chunk = os.read(descriptor, _STREAM_CHUNK_BYTES)
            if not chunk:
                break
            consumed += len(chunk)
            digest.update(chunk)
        _require_unchanged(descriptor, before, label)
        if consumed != before.size:
            raise HelperSpoolError(f"{label} changed size while it was being read")
        return before, digest.hexdigest()
    finally:
        os.close(descriptor)


def _read_small_regular(
    path: Path,
    label: str,
    *,
    optional: bool = False,
    directory_fd: int | None = None,
) -> tuple[bytes | None, RegularFileIdentity | None]:
    opened = _open_regular_descriptor(path, label, optional=optional, directory_fd=directory_fd)
    if opened is None:
        return None, None
    descriptor, before = opened
    try:
        if before.size > _MAX_LEDGER_BYTES:
            raise HelperSpoolError(f"{label} exceeds the bounded size limit")
        body = bytearray()
        while len(body) < before.size:
            chunk = os.read(descriptor, min(64 * 1024, before.size - len(body)))
            if not chunk:
                break
            body.extend(chunk)
        _require_unchanged(descriptor, before, label)
        if len(body) != before.size:
            raise HelperSpoolError(f"{label} changed size while it was being read")
        return bytes(body), before
    finally:
        os.close(descriptor)


@dataclass(frozen=True)
class _IndexInspection:
    identity: RegularFileIdentity
    sha256: str
    frame_count: int
    indexed_sample_count: int
    first_capture_time_100ns: int | None
    last_capture_time_100ns: int | None
    reasons: tuple[str, ...]


def _inspect_index_stream(
    path: Path,
    *,
    pcm_byte_count: int,
) -> _IndexInspection:
    """Validate a frame index with constant-size records and buffers."""

    opened = _open_regular_descriptor(path, "frame-index spool")
    assert opened is not None
    descriptor, before = opened
    digest = hashlib.sha256()
    reasons: list[str] = []
    expected_record = 0
    expected_start = 0
    expected_offset = 0
    coverage_end = 0
    frame_count = 0
    indexed_sample_count = 0
    first_capture: int | None = None
    last_capture: int | None = None
    buffer = bytearray()
    consumed = 0
    stop_parsing = False
    try:
        while True:
            chunk = os.read(descriptor, 64 * 1024)
            if not chunk:
                break
            consumed += len(chunk)
            digest.update(chunk)
            if stop_parsing:
                continue
            buffer.extend(chunk)
            while len(buffer) >= INDEX_RECORD_SIZE:
                record = bytes(buffer[:INDEX_RECORD_SIZE])
                del buffer[:INDEX_RECORD_SIZE]
                (
                    magic,
                    version,
                    record_size,
                    record_index,
                    start_sample,
                    capture_time,
                    native_rate,
                    samples,
                    pcm_offset,
                ) = _INDEX.unpack(record)
                position = frame_count
                if magic != INDEX_MAGIC:
                    reasons.append(f"index_record_{position}:bad_magic")
                    stop_parsing = True
                    buffer.clear()
                    break
                if version != INDEX_VERSION:
                    reasons.append(
                        f"index_record_{position}:unsupported_version:{version}")
                    stop_parsing = True
                    buffer.clear()
                    break
                if record_size != INDEX_RECORD_SIZE:
                    reasons.append(
                        f"index_record_{position}:bad_record_size:{record_size}")
                    stop_parsing = True
                    buffer.clear()
                    break

                if record_index != expected_record:
                    relation = "overlap" if record_index < expected_record else "gap"
                    reasons.append(f"index_record_{position}:record_index_{relation}")
                if start_sample != expected_start:
                    relation = "overlap" if start_sample < expected_start else "gap"
                    reasons.append(
                        f"index_record_{position}:sample_coordinate_{relation}")
                if pcm_offset != expected_offset:
                    relation = "overlap" if pcm_offset < expected_offset else "gap"
                    reasons.append(f"index_record_{position}:pcm_coordinate_{relation}")
                native_ok = _MIN_NATIVE_SAMPLE_RATE <= native_rate <= _MAX_NATIVE_SAMPLE_RATE
                samples_ok = 1 <= samples <= _MAX_FRAME_SAMPLES
                if not native_ok:
                    reasons.append(
                        f"index_record_{position}:invalid_native_sample_rate")
                if not samples_ok:
                    reasons.append(f"index_record_{position}:invalid_frame_count")

                byte_count = samples * SAMPLE_BYTES
                claimed_end = pcm_offset + byte_count
                if claimed_end > pcm_byte_count:
                    reasons.append(f"index_record_{position}:truncated_pcm_frame")
                if pcm_offset > coverage_end and coverage_end < pcm_byte_count:
                    reasons.append(
                        f"unindexed_pcm_range:{coverage_end}:"
                        f"{min(pcm_offset, pcm_byte_count)}")
                if pcm_offset < coverage_end:
                    reasons.append(
                        f"overlapping_pcm_range:{pcm_offset}:"
                        f"{min(coverage_end, claimed_end)}")
                coverage_end = max(coverage_end, min(claimed_end, pcm_byte_count))

                if frame_count and last_capture is not None and capture_time < last_capture:
                    reasons.append(f"index_record_{position}:clock_regression")
                if first_capture is None:
                    first_capture = capture_time
                last_capture = capture_time
                frame_count += 1
                if native_ok and samples_ok and claimed_end <= pcm_byte_count:
                    indexed_sample_count += samples
                expected_record = record_index + 1
                expected_start = start_sample + samples
                expected_offset = claimed_end

        _require_unchanged(descriptor, before, "frame-index spool")
        if consumed != before.size:
            raise HelperSpoolError(
                "frame-index spool changed size while it was being read")
        trailing = before.size % INDEX_RECORD_SIZE
        if trailing:
            reasons.append(f"torn_index_tail:{trailing}_bytes")
        if coverage_end < pcm_byte_count:
            reasons.append(
                f"unindexed_pcm_tail:{pcm_byte_count - coverage_end}_bytes")
        return _IndexInspection(
            identity=before,
            sha256=digest.hexdigest(),
            frame_count=frame_count,
            indexed_sample_count=indexed_sample_count,
            first_capture_time_100ns=first_capture,
            last_capture_time_100ns=last_capture,
            reasons=_unique(reasons),
        )
    finally:
        os.close(descriptor)


def _native_budget_authority_reasons(pcm_path: Path, ledger) -> list[str]:
    """Keep retired candidate spools out of the HWM recovery path."""
    if (isinstance(ledger, dict) and (
        "native_budget_selection" in ledger or "checkpoint_history" in ledger
    )) or (pcm_path.parent / "capture-native-budget.v1.json").exists() or Path(
        str(pcm_path) + ".native-budget.json"
    ).exists():
        return ["ledger_native_budget_authority_invalid"]
    return []


def _validate_ledger_inspection(
    ledger: Mapping[str, Any] | None,
    *,
    session_id: str,
    source: str,
    stream_epoch: int,
    pcm_byte_count: int,
    frame_count: int,
    first_capture_time_100ns: int | None,
    last_capture_time_100ns: int | None,
    digest: str,
) -> tuple[list[str], list[str]]:
    """Ledger validation equivalent to the compatibility in-memory path."""

    if ledger is None:
        return [], []
    reasons: list[str] = []
    observations: list[str] = []
    if "native_budget_selection" in ledger or "checkpoint_history" in ledger:
        reasons.append("ledger_native_budget_authority_invalid")
    expected_scalars: dict[str, Any] = {
        # Candidate extension is additional authority, never silently downgraded.
        "schema_version": 1,
        "session_id": session_id,
        "source": source,
        "stream_epoch": stream_epoch,
        "durable_sample_count": pcm_byte_count // SAMPLE_BYTES,
        "durable_byte_count": pcm_byte_count,
        "frame_count": frame_count,
        "sha256": digest,
    }
    for field, expected in expected_scalars.items():
        actual = ledger.get(field)
        if (
            (_is_int(expected) and (not _is_int(actual) or actual != expected))
            or (not _is_int(expected) and actual != expected)
        ):
            reasons.append(f"ledger_{field}_mismatch")
    audio_format = ledger.get("format")
    if not isinstance(audio_format, dict) or (
        audio_format.get("pcm") != "s16le"
        or audio_format.get("sample_rate") != SAMPLE_RATE
        or audio_format.get("channels") != CHANNELS
    ):
        reasons.append("ledger_format_mismatch")
    ledger_first = ledger.get("first_capture_time_100ns")
    ledger_last = ledger.get("last_capture_time_100ns")
    if ledger_first != first_capture_time_100ns or (
        first_capture_time_100ns is not None and not _is_int(ledger_first)
    ):
        reasons.append("ledger_first_capture_time_mismatch")
    if ledger_last != last_capture_time_100ns or (
        last_capture_time_100ns is not None and not _is_int(ledger_last)
    ):
        reasons.append("ledger_last_capture_time_mismatch")

    checkpoints = ledger.get("checkpoints")
    if not isinstance(checkpoints, list):
        reasons.append("ledger_checkpoints_invalid")
    else:
        prior = (-1, -1, -1)
        limits = (pcm_byte_count // SAMPLE_BYTES, pcm_byte_count, frame_count)
        for position, checkpoint in enumerate(checkpoints):
            if not isinstance(checkpoint, dict):
                reasons.append(f"ledger_checkpoint_{position}:invalid")
                continue
            values = tuple(
                checkpoint.get(field)
                for field in (
                    "durable_sample_count", "durable_byte_count", "frame_count")
            )
            if not all(_is_int(value) and value >= 0 for value in values):
                reasons.append(f"ledger_checkpoint_{position}:invalid_counts")
                continue
            if values < prior:
                reasons.append(f"ledger_checkpoint_{position}:regression")
            if any(value > limit for value, limit in zip(values, limits)):
                reasons.append(
                    f"ledger_checkpoint_{position}:exceeds_durable_range")
            checkpoint_time = checkpoint.get("capture_time_100ns")
            if checkpoint_time is not None and (
                not _is_int(checkpoint_time) or checkpoint_time < 0
            ):
                reasons.append(
                    f"ledger_checkpoint_{position}:invalid_capture_time")
            prior = values

    clean_eos = ledger.get("clean_eos")
    if clean_eos is not True:
        reasons.append("ledger_unclean_eos")
    numeric_fields = (
        "network_emitted_sequence",
        "network_emitted_sample_end",
        "network_dropped_chunks",
        "network_acknowledged_sample_end",
    )
    if not all(_is_int(ledger.get(field)) and ledger[field] >= 0
               for field in numeric_fields):
        reasons.append("ledger_network_counts_invalid")
        return reasons, observations
    acknowledged_sequence = ledger.get("network_acknowledged_sequence")
    if acknowledged_sequence is not None and (
        not _is_int(acknowledged_sequence) or acknowledged_sequence < 0
    ):
        reasons.append("ledger_network_acknowledged_sequence_invalid")
    emitted_sequence = ledger["network_emitted_sequence"]
    emitted_end = ledger["network_emitted_sample_end"]
    dropped = ledger["network_dropped_chunks"]
    acknowledged_end = ledger["network_acknowledged_sample_end"]
    if emitted_sequence > frame_count:
        reasons.append("ledger_network_sequence_exceeds_frame_count")
    if emitted_end > pcm_byte_count // SAMPLE_BYTES or acknowledged_end > emitted_end:
        reasons.append("ledger_network_range_exceeds_durable")
    if clean_eos is True and emitted_sequence:
        if acknowledged_sequence != emitted_sequence - 1 or acknowledged_end != emitted_end:
            reasons.append("ledger_clean_eos_ack_mismatch")
    _validate_network_ack_anomalies(ledger, reasons, observations)
    if (dropped or emitted_sequence < frame_count
            or emitted_end < pcm_byte_count // SAMPLE_BYTES):
        observations.append("transport_recovery_required")
    return reasons, observations


def _ledger_index_authority_reasons(
    ledger: Mapping[str, Any] | None, index_sha256: str | None,
) -> list[str]:
    if ledger is None or "sqlite_hwm_owner" not in ledger:
        return []
    owner = ledger["sqlite_hwm_owner"]
    if not isinstance(owner, dict) or index_sha256 is None or owner.get("index_sha256") != index_sha256:
        return ["ledger_index_sha256_mismatch"]
    return []


def inspect_helper_spool_epoch(
    pcm_path: str | os.PathLike[str],
    *,
    session_id: str,
    source: str,
    stream_epoch: int,
) -> HelperSpoolEpochInspection:
    """Validate one epoch without loading PCM or its index into memory."""

    pcm_path_obj, index_path, ledger_path = _validate_request(
        pcm_path, session_id=session_id, source=source,
        stream_epoch=stream_epoch)
    pcm_identity, digest = _hash_regular_stream(pcm_path_obj, "PCM spool")
    reasons: list[str] = []
    if pcm_identity.size % SAMPLE_BYTES:
        reasons.append("odd_pcm_tail:1_byte")
    try:
        index = _inspect_index_stream(index_path, pcm_byte_count=pcm_identity.size)
    except HelperSpoolError as exc:
        if "is missing" not in str(exc):
            raise
        reasons.append("index_missing")
        if pcm_identity.size:
            reasons.append(f"unindexed_pcm_tail:{pcm_identity.size}_bytes")
        index = None
    ledger_body, ledger_identity = _read_small_regular(
        ledger_path, "capture spool ledger", optional=True)
    ledger = _load_ledger(ledger_body, reasons)
    reasons.extend(_native_budget_authority_reasons(pcm_path_obj, ledger))
    reasons.extend(_ledger_index_authority_reasons(ledger, index.sha256 if index else None))
    ledger_reasons, observations = _validate_ledger_inspection(
        ledger,
        session_id=session_id,
        source=source,
        stream_epoch=stream_epoch,
        pcm_byte_count=pcm_identity.size,
        frame_count=index.frame_count if index else 0,
        first_capture_time_100ns=(
            index.first_capture_time_100ns if index else None),
        last_capture_time_100ns=(
            index.last_capture_time_100ns if index else None),
        digest=digest,
    )
    if index:
        reasons.extend(index.reasons)
    reasons.extend(ledger_reasons)
    degraded = _unique(reasons)
    return HelperSpoolEpochInspection(
        session_id=session_id,
        source=source,
        stream_epoch=stream_epoch,
        pcm_path=pcm_path_obj,
        index_path=index_path,
        ledger_path=ledger_path,
        pcm_identity=pcm_identity,
        index_identity=index.identity if index else None,
        ledger_identity=ledger_identity,
        pcm_byte_count=pcm_identity.size,
        frame_count=index.frame_count if index else 0,
        indexed_sample_count=index.indexed_sample_count if index else 0,
        first_capture_time_100ns=(
            index.first_capture_time_100ns if index else None),
        last_capture_time_100ns=(
            index.last_capture_time_100ns if index else None),
        sha256=digest,
        index_sha256=index.sha256 if index else None,
        ledger_sha256=hashlib.sha256(ledger_body).hexdigest() if ledger_body is not None else None,
        ledger=ledger,
        degraded_reasons=degraded,
        publication_blockers=_publication_blockers(degraded),
        observations=_unique(observations),
    )


def _parse_frames(index: bytes, pcm: bytes) -> tuple[tuple[HelperSpoolFrame, ...], list[str]]:
    reasons: list[str] = []
    trailing = len(index) % INDEX_RECORD_SIZE
    if trailing:
        reasons.append(f"torn_index_tail:{trailing}_bytes")

    frames: list[HelperSpoolFrame] = []
    expected_record = 0
    expected_start = 0
    expected_offset = 0
    complete_bytes = len(index) - trailing
    for offset in range(0, complete_bytes, INDEX_RECORD_SIZE):
        (
            magic,
            version,
            record_size,
            record_index,
            start_sample,
            capture_time,
            native_rate,
            frame_count,
            pcm_offset,
        ) = _INDEX.unpack_from(index, offset)
        position = offset // INDEX_RECORD_SIZE
        if magic != INDEX_MAGIC:
            reasons.append(f"index_record_{position}:bad_magic")
            break
        if version != INDEX_VERSION:
            reasons.append(f"index_record_{position}:unsupported_version:{version}")
            break
        if record_size != INDEX_RECORD_SIZE:
            reasons.append(f"index_record_{position}:bad_record_size:{record_size}")
            break

        if record_index != expected_record:
            relation = "overlap" if record_index < expected_record else "gap"
            reasons.append(f"index_record_{position}:record_index_{relation}")
        if start_sample != expected_start:
            relation = "overlap" if start_sample < expected_start else "gap"
            reasons.append(f"index_record_{position}:sample_coordinate_{relation}")
        if pcm_offset != expected_offset:
            relation = "overlap" if pcm_offset < expected_offset else "gap"
            reasons.append(f"index_record_{position}:pcm_coordinate_{relation}")
        if not (_MIN_NATIVE_SAMPLE_RATE <= native_rate <= _MAX_NATIVE_SAMPLE_RATE):
            reasons.append(f"index_record_{position}:invalid_native_sample_rate")
        if not (1 <= frame_count <= _MAX_FRAME_SAMPLES):
            reasons.append(f"index_record_{position}:invalid_frame_count")

        byte_count = frame_count * SAMPLE_BYTES
        claimed_end = pcm_offset + byte_count
        available_end = min(claimed_end, len(pcm))
        available = b"" if pcm_offset >= len(pcm) else pcm[pcm_offset:available_end]
        frame_complete = (
            len(available) == byte_count
            and len(available) % SAMPLE_BYTES == 0
            and 1 <= frame_count <= _MAX_FRAME_SAMPLES
            and _MIN_NATIVE_SAMPLE_RATE <= native_rate <= _MAX_NATIVE_SAMPLE_RATE
        )
        if claimed_end > len(pcm):
            reasons.append(f"index_record_{position}:truncated_pcm_frame")
        frames.append(
            HelperSpoolFrame(
                record_index=record_index,
                start_sample=start_sample,
                capture_time_100ns=capture_time,
                native_sample_rate=native_rate,
                frame_count=frame_count,
                pcm_offset=pcm_offset,
                pcm=available[: len(available) - (len(available) % SAMPLE_BYTES)],
                complete=frame_complete,
            )
        )
        if len(frames) >= 2 and capture_time < frames[-2].capture_time_100ns:
            reasons.append(f"index_record_{position}:clock_regression")
        expected_record = record_index + 1
        expected_start = start_sample + frame_count
        expected_offset = pcm_offset + byte_count

    if len(pcm) % SAMPLE_BYTES:
        reasons.append("odd_pcm_tail:1_byte")

    claimed_intervals = sorted(
        (frame.pcm_offset, frame.pcm_offset + frame.byte_count)
        for frame in frames
        if frame.byte_count > 0
    )
    coverage_end = 0
    for start, end in claimed_intervals:
        if start > coverage_end and coverage_end < len(pcm):
            reasons.append(f"unindexed_pcm_range:{coverage_end}:{min(start, len(pcm))}")
        if start < coverage_end:
            reasons.append(f"overlapping_pcm_range:{start}:{min(coverage_end, end)}")
        coverage_end = max(coverage_end, min(end, len(pcm)))
    if coverage_end < len(pcm):
        reasons.append(f"unindexed_pcm_tail:{len(pcm) - coverage_end}_bytes")
    return tuple(frames), reasons


def _load_ledger(body: bytes | None, reasons: list[str]) -> Mapping[str, Any] | None:
    if body is None:
        reasons.append("ledger_missing")
        return None
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate helper ledger field")
            result[key] = value
        return result

    try:
        value = json.loads(body, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        reasons.append("ledger_invalid_json")
        return None
    if not isinstance(value, dict):
        reasons.append("ledger_not_an_object")
        return None
    return value


def read_sqlite_hwm_suffix(
    directory_fd: int,
    *,
    session_id: str,
    source: str,
    recorder_incarnation: str,
    lease_incarnation: str,
    inclusive_sequence: int,
    wire_sample_end: int,
    prefix_sha256: str,
    alignment: CaptureAlignment | None,
    shared_origin: bool = False,
    stream_epoch: int = 0,
    canonical_sample_end: int | None = None,
    session_fd: int | None = None,
) -> tuple[tuple[tuple[bytes, int], ...], str] | None:
    """Read aligned suffix frames and their native sample counts."""
    from audio_protocol import capture_timeline_expected_sample

    pcm_name = Path(f"{source}-epoch-{stream_epoch}.pcm")
    index_name = Path(f"{pcm_name}.frames")
    ledger_name = Path(f"{pcm_name}.ledger.json")
    body, ledger_identity = _read_small_regular(
        ledger_name, "sealed helper ledger", optional=True, directory_fd=directory_fd,
    )
    ledger = _load_ledger(body, []) or {}
    owner = ledger.get("sqlite_hwm_owner")
    if not isinstance(owner, dict):
        return None
    ledger_digest = hashlib.sha256(body).hexdigest()
    expected_index_digest = owner.get("index_sha256")
    sample_count = ledger.get("durable_sample_count")
    committed_frames = inclusive_sequence + 1
    frame_samples = _SQLITE_HWM_HELPER_FRAME_SAMPLES
    canonical_end = wire_sample_end if canonical_sample_end is None else canonical_sample_end
    base_samples = 0 if stream_epoch == 0 else canonical_end - wire_sample_end
    if (
        owner != {
            "recorder_incarnation": recorder_incarnation,
            "lease_incarnation": lease_incarnation,
            "index_sha256": expected_index_digest,
        }
        or not isinstance(expected_index_digest, str)
        or len(expected_index_digest) != 64
        or "native_budget_selection" in ledger
        or ledger.get("clean_eos") is not False
        or ledger.get("network_dropped_chunks") != 0
        or ledger.get("network_ack_anomalies") != []
        or wire_sample_end != committed_frames * frame_samples
        or base_samples < 0
        or (alignment is None and canonical_end != wire_sample_end)
        or (stream_epoch != 0 and (alignment is None or session_fd is None))
        or (alignment is not None and (
            not alignment.no_drop or alignment.cursor_after != canonical_end
        ))
        or not _is_int(sample_count)
        or (base_samples + sample_count) * SAMPLE_BYTES > _MAX_SQLITE_HWM_PROOF_BYTES
        or not (0 < (sample_count - wire_sample_end) * SAMPLE_BYTES <= _MAX_SQLITE_HWM_SUFFIX_BYTES)
    ):
        return None
    frame_count = (sample_count + frame_samples - 1) // frame_samples
    emitted = ledger.get("network_emitted_sequence")
    recovered_seal = alignment.recovered_helper_ledger_sha256 if alignment is not None else None
    if (
        not _is_int(emitted) or not 0 < emitted <= frame_count
        or (emitted < frame_count and alignment is None)
        or (recovered_seal is not None and recovered_seal != ledger_digest)
        or (committed_frames > emitted and recovered_seal is None)
    ):
        return None
    acknowledged = ledger.get("network_acknowledged_sequence")
    if acknowledged is not None and (
        not _is_int(acknowledged) or not 0 <= acknowledged < emitted
        or acknowledged > inclusive_sequence
    ):
        return None
    acknowledged_end = 0
    emitted_end = 0
    payloads = []
    index_digest = hashlib.sha256()
    pcm_digest = hashlib.sha256()
    canonical_digest = hashlib.sha256()
    with ExitStack() as stack:
        canonical = None
        if base_samples:
            canonical_name = Path(f"{source}.pcm")
            descriptor, canonical_identity = _open_regular_descriptor(
                canonical_name, "canonical capture PCM", directory_fd=session_fd,
            )
            canonical = stack.enter_context(os.fdopen(descriptor, "rb"))
            if canonical_identity.size != canonical_end * SAMPLE_BYTES:
                return None
            remaining = base_samples * SAMPLE_BYTES
            while remaining:
                block = canonical.read(min(remaining, _STREAM_CHUNK_BYTES))
                if not block:
                    return None
                canonical_digest.update(block)
                remaining -= len(block)
        opened = []
        for path, expected_bytes in (
            (pcm_name, sample_count * SAMPLE_BYTES),
            (index_name, frame_count * INDEX_RECORD_SIZE),
        ):
            descriptor, identity = _open_regular_descriptor(
                path, "sealed helper spool", directory_fd=directory_fd,
            )
            stream = stack.enter_context(os.fdopen(descriptor, "rb"))
            if identity.size != expected_bytes:
                return None
            opened.append((stream, identity))
        (pcm, pcm_identity), (index, index_identity) = opened
        first_capture_time = None
        previous_ticks = 0
        sample_end = 0
        canonical_cursor = base_samples
        for sequence in range(frame_count):
            raw_index = index.read(INDEX_RECORD_SIZE)
            if len(raw_index) != INDEX_RECORD_SIZE:
                return None
            index_digest.update(raw_index)
            magic, version, size, record, start, ticks, rate, samples, offset = _INDEX.unpack(raw_index)
            if first_capture_time is None:
                first_capture_time = ticks
                if (
                    alignment is not None and not shared_origin and stream_epoch == 0
                    and alignment.origin_100ns != ticks
                ):
                    return None
            prepend = 0
            if alignment is None:
                if ticks != first_capture_time + start * (10_000_000 // SAMPLE_RATE):
                    return None
            else:
                expected = capture_timeline_expected_sample(
                    ticks, alignment.origin_100ns, alignment.sample_rate,
                )
                delta = expected - canonical_cursor
                if ticks < previous_ticks or delta > alignment.max_gap_samples:
                    return None
                prepend = max(0, delta - alignment.deadband_samples)
                # Later epochs lack an independently stored start cursor.
                if prepend and stream_epoch != 0:
                    return None
                previous_ticks = ticks
            if (
                (magic, version, size, record) != (INDEX_MAGIC, INDEX_VERSION, INDEX_RECORD_SIZE, sequence)
                or start != sample_end
                or offset != start * SAMPLE_BYTES
                or not (_MIN_NATIVE_SAMPLE_RATE <= rate <= _MAX_NATIVE_SAMPLE_RATE)
                or samples != min(frame_samples, sample_count - start)
            ):
                return None
            frame = pcm.read(samples * SAMPLE_BYTES)
            if len(frame) != samples * SAMPLE_BYTES:
                return None
            sample_end += samples
            pcm_digest.update(frame)
            canonical_cursor += prepend + samples
            if canonical_cursor * SAMPLE_BYTES > _MAX_SQLITE_HWM_PROOF_BYTES:
                return None
            payload = bytes(prepend * SAMPLE_BYTES) + frame
            canonical_digest.update(payload)
            if sequence == inclusive_sequence:
                if canonical_cursor != canonical_end or canonical_digest.hexdigest() != prefix_sha256:
                    return None
            if sequence > inclusive_sequence:
                if (canonical_cursor - canonical_end) * SAMPLE_BYTES > _MAX_SQLITE_HWM_SUFFIX_BYTES:
                    return None
                payloads.append((payload, samples))
            if sequence == acknowledged:
                acknowledged_end = sample_end
            if sequence + 1 == emitted:
                emitted_end = sample_end
        if (
            pcm.read(1) or index.read(1)
            or index_digest.hexdigest() != expected_index_digest
            or emitted_end != ledger.get("network_emitted_sample_end")
            or acknowledged_end != ledger.get("network_acknowledged_sample_end")
        ):
            return None
        reasons, _ = _validate_ledger_inspection(
            ledger, session_id=session_id, source=source, stream_epoch=stream_epoch,
            pcm_byte_count=pcm_identity.size, frame_count=frame_count,
            first_capture_time_100ns=first_capture_time, last_capture_time_100ns=ticks,
            digest=pcm_digest.hexdigest(),
        )
        if _publication_blockers(reasons):
            return None
        if canonical is not None:
            _require_unchanged(canonical.fileno(), canonical_identity, "canonical capture PCM")
            _verify_optional_identity(
                canonical_name, canonical_identity, "canonical capture PCM", directory_fd=session_fd,
            )
        for stream, identity, name in (
            (pcm, pcm_identity, pcm_name), (index, index_identity, index_name),
        ):
            _require_unchanged(stream.fileno(), identity, "sealed helper spool")
            _verify_optional_identity(name, identity, "sealed helper spool", directory_fd=directory_fd)
        _verify_optional_identity(
            ledger_name, ledger_identity, "sealed helper ledger", directory_fd=directory_fd,
        )
    return tuple(payloads), ledger_digest


def _validate_ledger(
    ledger: Mapping[str, Any] | None,
    *,
    session_id: str,
    source: str,
    stream_epoch: int,
    frames: tuple[HelperSpoolFrame, ...],
    pcm: bytes,
    digest: str,
) -> tuple[list[str], list[str]]:
    if ledger is None:
        return [], []
    reasons: list[str] = []
    observations: list[str] = []
    if "native_budget_selection" in ledger or "checkpoint_history" in ledger:
        reasons.append("ledger_native_budget_authority_invalid")

    expected_scalars: dict[str, Any] = {
        "schema_version": 1,
        "session_id": session_id,
        "source": source,
        "stream_epoch": stream_epoch,
        "durable_sample_count": len(pcm) // SAMPLE_BYTES,
        "durable_byte_count": len(pcm),
        "frame_count": len(frames),
        "sha256": digest,
    }
    for field, expected in expected_scalars.items():
        actual = ledger.get(field)
        if (
            (_is_int(expected) and (not _is_int(actual) or actual != expected))
            or (not _is_int(expected) and actual != expected)
        ):
            reasons.append(f"ledger_{field}_mismatch")

    audio_format = ledger.get("format")
    if not isinstance(audio_format, dict) or (
        audio_format.get("pcm") != "s16le"
        or audio_format.get("sample_rate") != SAMPLE_RATE
        or audio_format.get("channels") != CHANNELS
    ):
        reasons.append("ledger_format_mismatch")

    first_time = frames[0].capture_time_100ns if frames else None
    last_time = frames[-1].capture_time_100ns if frames else None
    ledger_first = ledger.get("first_capture_time_100ns")
    ledger_last = ledger.get("last_capture_time_100ns")
    if ledger_first != first_time or (
        first_time is not None and not _is_int(ledger_first)
    ):
        reasons.append("ledger_first_capture_time_mismatch")
    if ledger_last != last_time or (last_time is not None and not _is_int(ledger_last)):
        reasons.append("ledger_last_capture_time_mismatch")

    checkpoints = ledger.get("checkpoints")
    if not isinstance(checkpoints, list):
        reasons.append("ledger_checkpoints_invalid")
    else:
        prior = (-1, -1, -1)
        limits = (len(pcm) // SAMPLE_BYTES, len(pcm), len(frames))
        for position, checkpoint in enumerate(checkpoints):
            if not isinstance(checkpoint, dict):
                reasons.append(f"ledger_checkpoint_{position}:invalid")
                continue
            values = tuple(
                checkpoint.get(field)
                for field in ("durable_sample_count", "durable_byte_count", "frame_count")
            )
            if not all(_is_int(value) and value >= 0 for value in values):
                reasons.append(f"ledger_checkpoint_{position}:invalid_counts")
                continue
            if values < prior:
                reasons.append(f"ledger_checkpoint_{position}:regression")
            if any(value > limit for value, limit in zip(values, limits)):
                reasons.append(f"ledger_checkpoint_{position}:exceeds_durable_range")
            checkpoint_time = checkpoint.get("capture_time_100ns")
            if checkpoint_time is not None and (
                not _is_int(checkpoint_time) or checkpoint_time < 0
            ):
                reasons.append(f"ledger_checkpoint_{position}:invalid_capture_time")
            prior = values

    clean_eos = ledger.get("clean_eos")
    if clean_eos is not True:
        reasons.append("ledger_unclean_eos")

    numeric_fields = (
        "network_emitted_sequence",
        "network_emitted_sample_end",
        "network_dropped_chunks",
        "network_acknowledged_sample_end",
    )
    if not all(_is_int(ledger.get(field)) and ledger[field] >= 0 for field in numeric_fields):
        reasons.append("ledger_network_counts_invalid")
        return reasons, observations
    acknowledged_sequence = ledger.get("network_acknowledged_sequence")
    if acknowledged_sequence is not None and (
        not _is_int(acknowledged_sequence) or acknowledged_sequence < 0
    ):
        reasons.append("ledger_network_acknowledged_sequence_invalid")

    emitted_sequence = ledger["network_emitted_sequence"]
    emitted_end = ledger["network_emitted_sample_end"]
    dropped = ledger["network_dropped_chunks"]
    acknowledged_end = ledger["network_acknowledged_sample_end"]
    if emitted_sequence > len(frames):
        reasons.append("ledger_network_sequence_exceeds_frame_count")
    if emitted_end > len(pcm) // SAMPLE_BYTES or acknowledged_end > emitted_end:
        reasons.append("ledger_network_range_exceeds_durable")
    if clean_eos is True and emitted_sequence:
        if acknowledged_sequence != emitted_sequence - 1 or acknowledged_end != emitted_end:
            reasons.append("ledger_clean_eos_ack_mismatch")
    _validate_network_ack_anomalies(ledger, reasons, observations)
    if dropped or emitted_sequence < len(frames) or emitted_end < len(pcm) // SAMPLE_BYTES:
        observations.append("transport_recovery_required")
    return reasons, observations


def load_helper_spool_epoch(
    pcm_path: str | os.PathLike[str],
    *,
    session_id: str,
    source: str,
    stream_epoch: int,
) -> HelperSpoolEpoch:
    """Load and validate one epoch without modifying any artifact.

    Unsafe identity/path conditions raise :class:`HelperSpoolError`.  Torn or
    internally inconsistent artifacts are returned as degraded evidence so a
    caller can preserve and diagnose the recoverable prefix.
    """

    pcm_path_obj, index_path, ledger_path = _validate_request(
        pcm_path,
        session_id=session_id,
        source=source,
        stream_epoch=stream_epoch,
    )
    pcm = _read_regular(pcm_path_obj, "PCM spool")
    assert pcm is not None
    index = _read_regular(index_path, "frame-index spool", optional=True)
    ledger_body = _read_regular(ledger_path, "capture spool ledger", optional=True)

    reasons: list[str] = []
    if index is None:
        reasons.append("index_missing")
        frames: tuple[HelperSpoolFrame, ...] = ()
        if pcm:
            reasons.append(f"unindexed_pcm_tail:{len(pcm)}_bytes")
    else:
        frames, frame_reasons = _parse_frames(index, pcm)
        reasons.extend(frame_reasons)

    digest = hashlib.sha256(pcm).hexdigest()
    ledger = _load_ledger(ledger_body, reasons)
    reasons.extend(_native_budget_authority_reasons(pcm_path_obj, ledger))
    if ledger is not None and "sqlite_hwm_owner" in ledger:
        reasons.extend(_ledger_index_authority_reasons(
            ledger, hashlib.sha256(index).hexdigest() if index is not None else None,
        ))
    ledger_reasons, observations = _validate_ledger(
        ledger,
        session_id=session_id,
        source=source,
        stream_epoch=stream_epoch,
        frames=frames,
        pcm=pcm,
        digest=digest,
    )
    reasons.extend(ledger_reasons)
    degraded_reasons = _unique(reasons)
    return HelperSpoolEpoch(
        session_id=session_id,
        source=source,
        stream_epoch=stream_epoch,
        pcm_path=pcm_path_obj,
        index_path=index_path,
        ledger_path=ledger_path,
        frames=frames,
        pcm=pcm,
        sha256=digest,
        ledger=ledger,
        degraded_reasons=degraded_reasons,
        publication_blockers=_publication_blockers(degraded_reasons),
        observations=_unique(observations),
    )


def reconstruct_helper_spool_source(
    epochs: Iterable[HelperSpoolEpoch],
    *,
    max_gap_samples: int = 2 * SAMPLE_RATE,
    origin_capture_time_100ns: int | None = None,
) -> HelperSpoolReconstruction:
    """Reconstruct exact s16le bytes from one source across helper epochs.

    Within one epoch, the append index's exact contiguous ``start_sample``
    coordinates are authoritative; callback scheduling jitter must never
    invent gaps or overlaps between already-proven adjacent PCM.  Capture
    clocks position only the first epoch against the shared dual-source origin
    and each later restart epoch against the prior epoch. Small restart gaps
    become explicit zero samples and restart overlaps are trimmed once. A gap above
    ``max_gap_samples`` is marked degraded and starts a new contiguous segment
    without allocating an unbounded silence buffer, matching the live
    timeline's fail-bounded behavior.  Stop-time dual-source reconciliation
    should pass the earliest frame clock across both sources as
    ``origin_capture_time_100ns`` so their leading silence shares one origin.
    """

    epoch_list = list(epochs)
    if not epoch_list:
        raise HelperSpoolError("at least one helper spool epoch is required")
    if not _is_int(max_gap_samples) or max_gap_samples < 0:
        raise HelperSpoolError("max_gap_samples must be a non-negative integer")
    if origin_capture_time_100ns is not None and (
        not _is_int(origin_capture_time_100ns) or origin_capture_time_100ns < 0
    ):
        raise HelperSpoolError(
            "origin_capture_time_100ns must be a non-negative integer or None"
        )

    session_id = epoch_list[0].session_id
    source = epoch_list[0].source
    if any(epoch.session_id != session_id for epoch in epoch_list):
        raise HelperSpoolError("all epochs must belong to one session")
    if any(epoch.source != source for epoch in epoch_list):
        raise HelperSpoolError("all epochs must belong to one source")

    reasons: list[str] = []
    blockers: list[str] = []
    observations: list[str] = []
    seen_epochs: dict[int, HelperSpoolEpoch] = {}
    selected: list[HelperSpoolEpoch] = []
    for epoch in sorted(epoch_list, key=lambda value: (value.stream_epoch, value.sha256)):
        prior = seen_epochs.get(epoch.stream_epoch)
        if prior is not None:
            if prior.sha256 != epoch.sha256:
                reason = f"epoch_{epoch.stream_epoch}:duplicate_epoch_digest_conflict"
                reasons.append(reason)
                blockers.append(reason)
            else:
                observations.append(f"epoch_{epoch.stream_epoch}:duplicate_epoch_ignored")
            continue
        seen_epochs[epoch.stream_epoch] = epoch
        selected.append(epoch)
        reasons.extend(
            f"epoch_{epoch.stream_epoch}:{reason}" for reason in epoch.degraded_reasons
        )
        observations.extend(
            f"epoch_{epoch.stream_epoch}:{observation}"
            for observation in epoch.observations
        )
        blockers.extend(
            f"epoch_{epoch.stream_epoch}:{reason}"
            for reason in epoch.publication_blockers
        )

    epoch_rows: list[tuple[HelperSpoolEpoch, tuple[HelperSpoolFrame, ...]]] = []
    for epoch in selected:
        usable: list[HelperSpoolFrame] = []
        for file_position, frame in enumerate(epoch.frames):
            if not frame.complete:
                reason = (
                    f"epoch_{epoch.stream_epoch}:"
                    f"index_record_{file_position}:unusable_frame"
                )
                reasons.append(reason)
                blockers.append(reason)
                continue
            usable.append(frame)
        if usable:
            epoch_rows.append((epoch, tuple(usable)))
    epoch_rows.sort(key=lambda value: value[0].stream_epoch)

    output = bytearray()
    selected_origin = origin_capture_time_100ns
    if epoch_rows:
        earliest = min(frames[0].capture_time_100ns for _, frames in epoch_rows)
        if selected_origin is None:
            selected_origin = earliest
        elif selected_origin > earliest:
            raise HelperSpoolError(
                "origin_capture_time_100ns is later than this source's first frame"
            )
        # Timeline cursor can jump beyond len(output) for a bounded large gap,
        # matching AudioTimeline's no-unbounded-silence behavior.
        cursor = 0
        prior_epoch = None
        for row_number, (epoch, frames) in enumerate(epoch_rows):
            capture_time = frames[0].capture_time_100ns
            stream_epoch = epoch.stream_epoch
            if prior_epoch is not None and capture_time < prior_epoch:
                reason = f"epoch_{stream_epoch}:epoch_clock_regression"
                reasons.append(reason)
                blockers.append(reason)
            prior_epoch = capture_time
            target = _capture_ticks_to_samples(capture_time - selected_origin)
            delta = target - cursor
            # Index validation already proved record/start/byte coordinates;
            # concatenate in that order and deliberately ignore per-callback
            # clock jitter inside this epoch.
            payload = b"".join(frame.pcm for frame in frames)
            if delta > max_gap_samples:
                reason = (
                    f"epoch_{stream_epoch}:epoch_timestamp_gap_exceeds_limit:"
                    f"{delta}_samples"
                )
                reasons.append(reason)
                blockers.append(reason)
                cursor = target
            elif delta > 0:
                if row_number == 0 and origin_capture_time_100ns is not None:
                    observations.append(f"leading_alignment_silence:{delta}_samples")
                else:
                    reason = (
                        f"epoch_{stream_epoch}:epoch_timestamp_gap:{delta}_samples"
                    )
                    reasons.append(reason)
                    blockers.append(reason)
                output.extend(b"\x00\x00" * delta)
                cursor += delta
            elif delta < 0:
                overlap = min(-delta, len(payload) // SAMPLE_BYTES)
                reason = (
                    f"epoch_{stream_epoch}:epoch_timestamp_overlap:"
                    f"{overlap}_samples"
                )
                reasons.append(reason)
                blockers.append(reason)
                payload = payload[overlap * SAMPLE_BYTES :]
            output.extend(payload)
            cursor += len(payload) // SAMPLE_BYTES

    return HelperSpoolReconstruction(
        session_id=session_id,
        source=source,
        stream_epochs=tuple(epoch.stream_epoch for epoch in selected),
        origin_capture_time_100ns=selected_origin,
        pcm=bytes(output),
        sample_count=len(output) // SAMPLE_BYTES,
        complete=not blockers,
        degraded_reasons=_unique(reasons),
        publication_blockers=_unique(blockers),
        observations=_unique(observations),
    )


def plan_helper_spool_source(
    epochs: Iterable[HelperSpoolEpochInspection],
    *,
    max_gap_samples: int = 2 * SAMPLE_RATE,
    origin_capture_time_100ns: int | None = None,
) -> HelperSpoolSourcePlan:
    """Build a disk-range reconstruction plan without materializing PCM."""

    epoch_list = list(epochs)
    if not epoch_list:
        raise HelperSpoolError("at least one helper spool epoch is required")
    if not _is_int(max_gap_samples) or max_gap_samples < 0:
        raise HelperSpoolError("max_gap_samples must be a non-negative integer")
    if origin_capture_time_100ns is not None and (
        not _is_int(origin_capture_time_100ns) or origin_capture_time_100ns < 0
    ):
        raise HelperSpoolError(
            "origin_capture_time_100ns must be a non-negative integer or None")
    session_id = epoch_list[0].session_id
    source = epoch_list[0].source
    if any(epoch.session_id != session_id for epoch in epoch_list):
        raise HelperSpoolError("all epochs must belong to one session")
    if any(epoch.source != source for epoch in epoch_list):
        raise HelperSpoolError("all epochs must belong to one source")

    reasons: list[str] = []
    blockers: list[str] = []
    observations: list[str] = []
    seen_epochs: dict[int, HelperSpoolEpochInspection] = {}
    selected: list[HelperSpoolEpochInspection] = []
    for epoch in sorted(epoch_list, key=lambda value: (value.stream_epoch, value.sha256)):
        prior = seen_epochs.get(epoch.stream_epoch)
        if prior is not None:
            if prior.sha256 != epoch.sha256:
                reason = f"epoch_{epoch.stream_epoch}:duplicate_epoch_digest_conflict"
                reasons.append(reason)
                blockers.append(reason)
            else:
                observations.append(f"epoch_{epoch.stream_epoch}:duplicate_epoch_ignored")
            continue
        seen_epochs[epoch.stream_epoch] = epoch
        selected.append(epoch)
        reasons.extend(
            f"epoch_{epoch.stream_epoch}:{reason}"
            for reason in epoch.degraded_reasons)
        blockers.extend(
            f"epoch_{epoch.stream_epoch}:{reason}"
            for reason in epoch.publication_blockers)
        observations.extend(
            f"epoch_{epoch.stream_epoch}:{reason}"
            for reason in epoch.observations)

    usable = [
        epoch for epoch in selected
        if epoch.frame_count and epoch.first_capture_time_100ns is not None
    ]
    segments: list[HelperSpoolSegment] = []
    selected_origin = origin_capture_time_100ns
    cursor = 0
    if usable:
        earliest = min(
            int(epoch.first_capture_time_100ns) for epoch in usable)
        if selected_origin is None:
            selected_origin = earliest
        elif selected_origin > earliest:
            raise HelperSpoolError(
                "origin_capture_time_100ns is later than this source's first frame")
        prior_epoch_time: int | None = None
        for row_number, epoch in enumerate(usable):
            capture_time = int(epoch.first_capture_time_100ns)
            if prior_epoch_time is not None and capture_time < prior_epoch_time:
                reason = f"epoch_{epoch.stream_epoch}:epoch_clock_regression"
                reasons.append(reason)
                blockers.append(reason)
            prior_epoch_time = capture_time
            target = _capture_ticks_to_samples(capture_time - selected_origin)
            delta = target - cursor
            offset = 0
            byte_count = epoch.pcm_byte_count
            if delta > max_gap_samples:
                reason = (
                    f"epoch_{epoch.stream_epoch}:epoch_timestamp_gap_exceeds_limit:"
                    f"{delta}_samples")
                reasons.append(reason)
                blockers.append(reason)
                cursor = target
            elif delta > 0:
                if row_number == 0 and origin_capture_time_100ns is not None:
                    observations.append(f"leading_alignment_silence:{delta}_samples")
                else:
                    reason = (
                        f"epoch_{epoch.stream_epoch}:epoch_timestamp_gap:"
                        f"{delta}_samples")
                    reasons.append(reason)
                    blockers.append(reason)
                segments.append(HelperSpoolSegment(
                    path=None, identity=None, offset=0,
                    byte_count=delta * SAMPLE_BYTES))
                cursor += delta
            elif delta < 0:
                overlap = min(-delta, byte_count // SAMPLE_BYTES)
                reason = (
                    f"epoch_{epoch.stream_epoch}:epoch_timestamp_overlap:"
                    f"{overlap}_samples")
                reasons.append(reason)
                blockers.append(reason)
                offset = overlap * SAMPLE_BYTES
                byte_count -= offset
            if byte_count:
                segments.append(HelperSpoolSegment(
                    path=epoch.pcm_path,
                    identity=epoch.pcm_identity,
                    offset=offset,
                    byte_count=byte_count))
            cursor += byte_count // SAMPLE_BYTES

    return HelperSpoolSourcePlan(
        session_id=session_id,
        source=source,
        stream_epochs=tuple(epoch.stream_epoch for epoch in selected),
        origin_capture_time_100ns=selected_origin,
        epochs=tuple(selected),
        segments=tuple(segments),
        sample_count=sum(segment.byte_count for segment in segments) // SAMPLE_BYTES,
        complete=not blockers,
        degraded_reasons=_unique(reasons),
        publication_blockers=_unique(blockers),
        observations=_unique(observations),
    )


def _verify_optional_identity(
    path: Path,
    expected: RegularFileIdentity | None,
    label: str,
    *,
    directory_fd: int | None = None,
) -> None:
    opened = _open_regular_descriptor(
        path, label, optional=expected is None, directory_fd=directory_fd,
    )
    if expected is None:
        if opened is not None:
            descriptor, _ = opened
            os.close(descriptor)
            raise HelperSpoolError(f"{label} appeared after validation")
        return
    if opened is None:
        raise HelperSpoolError(f"{label} disappeared after validation")
    descriptor, actual = opened
    os.close(descriptor)
    if actual != expected:
        raise HelperSpoolError(f"{label} changed after validation")


def verify_plan_artifacts_unchanged(plan: HelperSpoolSourcePlan) -> None:
    """Recheck PCM/index/ledger identities immediately before publication."""

    for epoch in plan.epochs:
        _verify_optional_identity(
            epoch.pcm_path, epoch.pcm_identity, "PCM spool")
        _verify_optional_identity(
            epoch.index_path, epoch.index_identity, "frame-index spool")
        _verify_optional_identity(
            epoch.ledger_path, epoch.ledger_identity, "capture spool ledger")


def iter_helper_spool_plan(
    plan: HelperSpoolSourcePlan,
    *,
    chunk_bytes: int = _STREAM_CHUNK_BYTES,
) -> Iterator[bytes]:
    """Yield reconstructed bytes with bounded memory and swap detection."""

    if not plan.complete:
        raise HelperSpoolError("blocked helper spool plan cannot be streamed")
    if not _is_int(chunk_bytes) or chunk_bytes <= 0:
        raise HelperSpoolError("chunk_bytes must be a positive integer")
    verify_plan_artifacts_unchanged(plan)
    zero_chunk = b"\x00" * min(chunk_bytes, _STREAM_CHUNK_BYTES)
    for segment in plan.segments:
        remaining = segment.byte_count
        if segment.path is None:
            while remaining:
                amount = min(remaining, len(zero_chunk))
                yield zero_chunk[:amount]
                remaining -= amount
            continue
        opened = _open_regular_descriptor(segment.path, "PCM spool")
        assert opened is not None
        descriptor, before = opened
        try:
            if before != segment.identity:
                raise HelperSpoolError("PCM spool changed after validation")
            os.lseek(descriptor, segment.offset, os.SEEK_SET)
            while remaining:
                chunk = os.read(descriptor, min(chunk_bytes, remaining))
                if not chunk:
                    raise HelperSpoolError(
                        "PCM spool ended before its validated range")
                remaining -= len(chunk)
                yield chunk
            _require_unchanged(descriptor, before, "PCM spool")
        finally:
            os.close(descriptor)


def hash_helper_spool_plan(plan: HelperSpoolSourcePlan) -> str:
    digest = hashlib.sha256()
    for chunk in iter_helper_spool_plan(plan):
        digest.update(chunk)
    return digest.hexdigest()


def compare_helper_spool_plan(
    plan: HelperSpoolSourcePlan,
    target: str | os.PathLike[str],
) -> tuple[bool, str]:
    """Compare canonical bytes exactly while always computing plan SHA-256."""

    target_path = Path(target)
    opened = _open_regular_descriptor(
        target_path, "canonical PCM target", optional=True)
    target_descriptor: int | None = None
    target_identity: RegularFileIdentity | None = None
    if opened is not None:
        target_descriptor, target_identity = opened
    equal = target_identity is not None and (
        target_identity.size == plan.sample_count * SAMPLE_BYTES)
    digest = hashlib.sha256()
    try:
        for chunk in iter_helper_spool_plan(plan):
            digest.update(chunk)
            if target_descriptor is None or not equal:
                continue
            target_chunk = bytearray()
            while len(target_chunk) < len(chunk):
                part = os.read(target_descriptor, len(chunk) - len(target_chunk))
                if not part:
                    equal = False
                    break
                target_chunk.extend(part)
            if equal and target_chunk != chunk:
                equal = False
        if target_descriptor is not None and target_identity is not None:
            _require_unchanged(
                target_descriptor, target_identity, "canonical PCM target")
    finally:
        if target_descriptor is not None:
            os.close(target_descriptor)
    return equal, digest.hexdigest()


def hash_regular_file(
    path: str | os.PathLike[str],
    *,
    expected_size: int | None = None,
) -> str:
    identity, digest = _hash_regular_stream(
        Path(path), "canonical PCM target")
    if expected_size is not None and identity.size != expected_size:
        raise HelperSpoolError("canonical PCM target has an unexpected size")
    return digest


@dataclass(frozen=True)
class _CaptureAlignTraceSummary:
    """Per-source pad/drop totals recorded by ``AudioTimeline.align()``'s
    optional trace (WP-C1 Part D).

    ``unreadable`` distinguishes two different situations so the caller can
    fail closed only when it actually matters:

    - No trace file at all -> ``unreadable=False``, empty dicts. The
      diagnostic defaults off and predates this fix, so a session that never
      produced one is not thereby proven dirty; the pre-existing wire-level
      gate still applies unchanged.
    - A trace file exists but cannot be trusted (unparseable JSON, wrong
      types, negative sample counts) -> ``unreadable=True``. This fails
      closed: cleanup is blocked rather than silently ignoring evidence it
      could not verify.
    """

    drop_samples: Mapping[str, int]
    prepend_samples: Mapping[str, int]
    event_count: Mapping[str, int]
    unreadable: bool


def _summarize_capture_align_trace(
    trace_path: Path, *, sources: Iterable[str],
) -> _CaptureAlignTraceSummary:
    """Sum per-channel ``drop_samples``/``prepend_samples`` from a trace file.

    Bounded by construction: ``AudioTimeline`` caps the file at
    ``trace_max_lines`` (default 50,000) before this ever runs, so a full
    parse stays cheap even for a pathological session.
    """

    empty = _CaptureAlignTraceSummary({}, {}, {}, unreadable=False)
    wanted = set(sources)
    try:
        raw = trace_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return empty
    except OSError:
        return _CaptureAlignTraceSummary({}, {}, {}, unreadable=True)

    drop_samples: dict[str, int] = {}
    prepend_samples: dict[str, int] = {}
    event_count: dict[str, int] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            return _CaptureAlignTraceSummary({}, {}, {}, unreadable=True)
        if not isinstance(row, dict):
            return _CaptureAlignTraceSummary({}, {}, {}, unreadable=True)
        channel = row.get("channel")
        drop = row.get("drop_samples", 0)
        prepend = row.get("prepend_samples", 0)
        if (
            not isinstance(channel, str)
            or not _is_int(drop) or drop < 0
            or not _is_int(prepend) or prepend < 0
        ):
            return _CaptureAlignTraceSummary({}, {}, {}, unreadable=True)
        if wanted and channel not in wanted:
            continue
        drop_samples[channel] = drop_samples.get(channel, 0) + drop
        prepend_samples[channel] = prepend_samples.get(channel, 0) + prepend
        event_count[channel] = event_count.get(channel, 0) + 1
    return _CaptureAlignTraceSummary(
        drop_samples, prepend_samples, event_count, unreadable=False)


def _require_clean_capture_align_trace(
    spool_directory: Path, plans: Iterable[HelperSpoolSourcePlan],
) -> None:
    """Refuse cleanup if this session's own trace proves align() altered audio.

    See ``_CaptureAlignTraceSummary`` for the absent-vs-unreadable distinction.
    Raising ``HelperSpoolError`` here is the existing, already-handled
    contract: ``session_recovery.reconcile_native_helper_spools`` already
    catches it and records ``spool_cleanup_deferred:<reason>`` instead of
    deleting anything, so this integrates with zero changes to that caller.
    """

    plan_list = list(plans)
    summary = _summarize_capture_align_trace(
        spool_directory.parent / _CAPTURE_ALIGN_TRACE_FILENAME,
        sources=(plan.source for plan in plan_list),
    )
    if summary.unreadable:
        raise HelperSpoolError(
            "helper spool cleanup blocked: capture_align_trace.jsonl exists "
            "but could not be parsed as evidence the session is clean")
    for plan in plan_list:
        dropped = summary.drop_samples.get(plan.source, 0)
        if dropped > 0:
            raise HelperSpoolError(
                f"helper spool cleanup blocked for {plan.source!r}: "
                f"capture_align_trace recorded {dropped} dropped sample(s) "
                "-- wire-level accounting cannot see this, so redundant "
                "spool evidence is retained for investigation"
            )
        padded = summary.prepend_samples.get(plan.source, 0)
        if padded > CAPTURE_CLEANUP_MAX_PAD_SAMPLES:
            raise HelperSpoolError(
                f"helper spool cleanup blocked for {plan.source!r}: "
                f"capture_align_trace recorded {padded} padded sample(s), "
                f"above the {CAPTURE_CLEANUP_MAX_PAD_SAMPLES}-sample "
                "evidence-preservation threshold"
            )


def _identity_payload(identity: RegularFileIdentity) -> dict[str, int]:
    return {
        "device": identity.device,
        "inode": identity.inode,
        "size": identity.size,
        "mtime_ns": identity.mtime_ns,
    }


def _identity_from_payload(value: Any) -> RegularFileIdentity:
    if not isinstance(value, dict) or set(value) != {
        "device", "inode", "size", "mtime_ns",
    }:
        raise HelperSpoolError("cohort artifact identity is invalid")
    if any(not _is_int(item) or item < 0 for item in value.values()):
        raise HelperSpoolError("cohort artifact identity fields are invalid")
    return RegularFileIdentity(
        device=value["device"], inode=value["inode"], size=value["size"],
        mtime_ns=value["mtime_ns"],
    )


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(
        directory, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.parent / f".{path.name}.{uuid.uuid4()}.tmp"
    descriptor = None
    try:
        descriptor = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        payload = json.dumps(
            value, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8") + b"\n"
        offset = 0
        while offset < len(payload):
            written = os.write(descriptor, payload[offset:])
            if written <= 0:
                raise OSError("helper reconciliation write made no progress")
            offset += written
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = None
        os.replace(temporary, path)
        # Rename durability is part of publication. Cleanup may not start if
        # this directory barrier fails.
        _fsync_directory(path.parent)
    except BaseException:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _read_json_regular(
        path: Path, label: str, *, optional: bool = False,
) -> dict[str, Any] | None:
    body = _read_regular(path, label, optional=optional)
    if body is None:
        return None
    if not body or len(body) > _MAX_LEDGER_BYTES:
        raise HelperSpoolError(f"{label} has an invalid size")
    try:
        value = json.loads(body.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise HelperSpoolError(f"{label} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise HelperSpoolError(f"{label} must contain a JSON object")
    return value


def _validated_sources(value: Any, label: str) -> tuple[str, ...]:
    if (
        not isinstance(value, list) or not value
        or any(
            not isinstance(source, str) or source not in _SOURCE_NAMES
            for source in value
        )
        or len(set(value)) != len(value)
        or value != sorted(value)
    ):
        raise HelperSpoolError(f"{label} source set is invalid")
    return tuple(value)


def _validated_digest(value: Any, label: str) -> str:
    if (
        not isinstance(value, str) or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise HelperSpoolError(f"{label} digest is invalid")
    return value


def _load_reconciliation_cohort(
        spool: Path, *, session_id: str,
) -> dict[str, Any] | None:
    cohort = _read_json_regular(
        spool / RECONCILIATION_COHORT_NAME,
        "helper reconciliation cohort", optional=True)
    if cohort is None:
        return None
    if set(cohort) != {
        "schema_version", "kind", "cohort_id", "session_id",
        "expected_sources", "shared_origin_capture_time_100ns", "sources",
    }:
        raise HelperSpoolError("helper reconciliation cohort fields are invalid")
    schema = cohort["schema_version"]
    if (
        type(schema) is not int or schema not in (1, _RECONCILIATION_COHORT_SCHEMA)
        or cohort["kind"] != _RECONCILIATION_KIND
        or cohort["session_id"] != session_id
    ):
        raise HelperSpoolError("helper reconciliation cohort identity is invalid")
    try:
        uuid.UUID(cohort["cohort_id"])
    except (ValueError, AttributeError, TypeError) as exc:
        raise HelperSpoolError("helper reconciliation cohort id is invalid") from exc
    expected_sources = _validated_sources(
        cohort["expected_sources"], "helper reconciliation cohort")
    shared_origin = cohort["shared_origin_capture_time_100ns"]
    if shared_origin is not None and (
        not _is_int(shared_origin) or shared_origin < 0
    ):
        raise HelperSpoolError("helper reconciliation shared origin is invalid")
    sources = cohort["sources"]
    if not isinstance(sources, dict) or set(sources) != set(expected_sources):
        raise HelperSpoolError("helper reconciliation cohort sources conflict")
    for source in expected_sources:
        row = sources[source]
        fields = {
            "stream_epochs", "sample_count", "canonical_sha256",
            "deletion_artifacts",
        }
        if schema == _RECONCILIATION_COHORT_SCHEMA:
            fields.add("retained_ledgers")
        if not isinstance(row, dict) or set(row) != fields:
            raise HelperSpoolError("helper reconciliation source fields are invalid")
        epochs = row["stream_epochs"]
        if (
            not isinstance(epochs, list) or not epochs
            or any(not _is_int(epoch) or epoch < 0 for epoch in epochs)
            or len(set(epochs)) != len(epochs)
            or epochs != sorted(epochs)
            or not _is_int(row["sample_count"])
            or row["sample_count"] <= 0
        ):
            raise HelperSpoolError("helper reconciliation source bounds are invalid")
        _validated_digest(
            row["canonical_sha256"], "helper reconciliation canonical")
        artifacts = row["deletion_artifacts"]
        if not isinstance(artifacts, list) or not artifacts:
            raise HelperSpoolError("helper reconciliation artifacts are invalid")
        expected_artifacts = {
            (f"{source}-epoch-{epoch}.pcm", "pcm")
            for epoch in epochs
        } | {
            (f"{source}-epoch-{epoch}.pcm.frames", "index")
            for epoch in epochs
        }
        observed_artifacts: set[tuple[str, str]] = set()
        for artifact in artifacts:
            if not isinstance(artifact, dict) or set(artifact) != {
                "path", "kind", "identity", "sha256",
            }:
                raise HelperSpoolError("helper reconciliation artifact fields are invalid")
            artifact_path = artifact["path"]
            artifact_kind = artifact["kind"]
            if (
                not isinstance(artifact_path, str) or not artifact_path
                or not isinstance(artifact_kind, str)
                or (artifact_path, artifact_kind) not in expected_artifacts
                or (artifact_path, artifact_kind) in observed_artifacts
            ):
                raise HelperSpoolError("helper reconciliation artifact path is invalid")
            observed_artifacts.add((artifact_path, artifact_kind))
            _identity_from_payload(artifact["identity"])
            _validated_digest(
                artifact["sha256"], "helper reconciliation artifact")
        if observed_artifacts != expected_artifacts:
            raise HelperSpoolError(
                "helper reconciliation artifact inventory is incomplete")
        if schema == _RECONCILIATION_COHORT_SCHEMA:
            ledgers = row["retained_ledgers"]
            expected_ledgers = [f"{source}-epoch-{epoch}.pcm.ledger.json" for epoch in epochs]
            if not isinstance(ledgers, list) or len(ledgers) != len(epochs):
                raise HelperSpoolError("helper reconciliation retained ledger inventory is invalid")
            for ledger, name in zip(ledgers, expected_ledgers, strict=True):
                if (not isinstance(ledger, dict) or set(ledger) != {"path", "identity", "sha256"}
                        or ledger["path"] != name):
                    raise HelperSpoolError("helper reconciliation retained ledger fields are invalid")
                _identity_from_payload(ledger["identity"])
                _validated_digest(ledger["sha256"], "helper reconciliation retained ledger")
    return cohort


def _verify_retained_ledgers(spool: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    for row in rows:
        for ledger in row.get("retained_ledgers", ()):
            path = spool / ledger["path"]
            body, identity = _read_small_regular(path, "helper reconciliation retained ledger")
            if (body is None or identity != _identity_from_payload(ledger["identity"])
                    or hashlib.sha256(body).hexdigest() != ledger["sha256"]):
                raise HelperSpoolError("helper reconciliation retained ledger changed")


def reconciliation_cohort_sources(
        spool_directory: str | os.PathLike[str], *, session_id: str,
) -> set[str] | None:
    """Return a strictly parsed cohort inventory without mutating artifacts."""
    spool = Path(spool_directory)
    _require_safe_directory(spool, "helper-spool directory")
    cohort = _load_reconciliation_cohort(spool, session_id=session_id)
    if cohort is None:
        return None
    return set(cohort["expected_sources"])


def reconciliation_marker_expected_sources(
        spool_directory: str | os.PathLike[str], *, session_id: str,
) -> set[str]:
    """Inventory legacy/new per-source markers without trusting coverage."""
    spool = Path(spool_directory)
    _require_safe_directory(spool, "helper-spool directory")
    expected: set[str] = set()
    for source in sorted(_SOURCE_NAMES):
        marker = _read_json_regular(
            spool / f"{source}-reconciled.json",
            "helper reconciliation marker", optional=True)
        if marker is None:
            continue
        if marker.get("session_id") != session_id or marker.get("source") != source:
            raise HelperSpoolError("helper reconciliation marker identity is invalid")
        schema = marker.get("schema_version")
        if schema == 1:
            expected.add(source)
        elif schema == _RECONCILIATION_MARKER_SCHEMA:
            expected.update(_validated_sources(
                marker.get("expected_sources"),
                "helper reconciliation marker"))
        else:
            raise HelperSpoolError("helper reconciliation marker schema is invalid")
    return expected


def reconcile_verified_helper_cohort(
        spool_directory: str | os.PathLike[str], *, session_id: str,
        requested_sources: Iterable[str] | None = None,
) -> dict[str, dict[str, Any]] | None:
    """Revalidate one published cohort and idempotently finish its cleanup."""
    spool = Path(spool_directory)
    _require_safe_directory(spool, "helper-spool directory")
    cohort = _load_reconciliation_cohort(spool, session_id=session_id)
    if cohort is None:
        return None
    expected = set(cohort["expected_sources"])
    requested = set(requested_sources or expected)
    if requested != expected:
        raise HelperSpoolError(
            "helper reconciliation requested a cohort source subset")

    # A prior process may have crashed after rename but before its directory
    # fsync. The visible manifest is not deletion authority until this retry
    # durably establishes that directory entry. This barrier must precede the
    # first unlink on every resume, not merely follow it.
    _fsync_directory(spool)

    shared_origin = cohort["shared_origin_capture_time_100ns"]
    residuals: list[tuple[Path, RegularFileIdentity, str]] = []
    declared_paths: set[str] = set()
    outcomes: dict[str, dict[str, Any]] = {}
    for source in cohort["expected_sources"]:
        row = cohort["sources"][source]
        marker = _read_json_regular(
            spool / f"{source}-reconciled.json",
            "helper reconciliation marker")
        assert marker is not None
        if set(marker) != {
            "schema_version", "cohort_id", "session_id", "source",
            "expected_sources", "shared_origin_capture_time_100ns",
            "stream_epochs", "sample_count", "canonical_sha256", "cleanup",
        } or (
            marker["schema_version"] != _RECONCILIATION_MARKER_SCHEMA
            or marker["cohort_id"] != cohort["cohort_id"]
            or marker["session_id"] != session_id
            or marker["source"] != source
            or marker["expected_sources"] != cohort["expected_sources"]
            or marker["shared_origin_capture_time_100ns"] != shared_origin
            or marker["stream_epochs"] != row["stream_epochs"]
            or marker["sample_count"] != row["sample_count"]
            or marker["canonical_sha256"] != row["canonical_sha256"]
            or marker["cleanup"]
            != "canonical_verified_before_redundant_spool_removal"
        ):
            raise HelperSpoolError(
                "helper reconciliation marker conflicts with cohort")
        canonical = spool.parent / f"{source}.pcm"
        canonical_digest = hash_regular_file(
            canonical, expected_size=row["sample_count"] * SAMPLE_BYTES)
        if canonical_digest != row["canonical_sha256"]:
            raise HelperSpoolError(
                "helper reconciliation canonical digest conflicts with cohort")
        for artifact in row["deletion_artifacts"]:
            artifact_path = spool / artifact["path"]
            if artifact["path"] in declared_paths:
                raise HelperSpoolError(
                    "helper reconciliation artifact is duplicated")
            declared_paths.add(artifact["path"])
            opened = _open_regular_descriptor(
                artifact_path, "helper reconciliation residual", optional=True)
            if opened is None:
                continue
            descriptor, actual_identity = opened
            os.close(descriptor)
            expected_identity = _identity_from_payload(artifact["identity"])
            if actual_identity != expected_identity:
                raise HelperSpoolError(
                    "helper reconciliation residual identity changed")
            _identity_again, residual_digest = _hash_regular_stream(
                artifact_path, "helper reconciliation residual")
            if residual_digest != artifact["sha256"]:
                raise HelperSpoolError(
                    "helper reconciliation residual digest changed")
            residuals.append((artifact_path, expected_identity, artifact["sha256"]))
        outcomes[source] = {
            "present": True, "complete": True, "published": False,
            "verified": True, "stream_epochs": list(row["stream_epochs"]),
            "sample_count": row["sample_count"],
            "origin_capture_time_100ns": shared_origin,
            "sha256": row["canonical_sha256"],
            "degraded_reasons": [], "publication_blockers": [],
            "observations": ["verified_reconciliation_cohort"],
            "spool_redundant_removed": True,
            "spool_evidence_marker": f"{source}-reconciled.json",
            "spool_evidence_cohort": RECONCILIATION_COHORT_NAME,
        }

    # A valid cohort is a closed source/artifact inventory. Unexpected raw,
    # index, or ledger artifacts cannot be silently ignored or planned with a
    # fresh shared origin. Ledgers for the exact committed epochs are retained
    # evidence and therefore derived (not deleted) members of the inventory.
    retained_ledgers = {
        f"{source}-epoch-{epoch}.pcm.ledger.json"
        for source in cohort["expected_sources"]
        for epoch in cohort["sources"][source]["stream_epochs"]
    }
    for name in os.listdir(spool):
        recognized_epoch_artifact = any(
            name.startswith(f"{source}-epoch-")
            for source in _SOURCE_NAMES
        )
        if (
            recognized_epoch_artifact
            and name not in declared_paths
            and name not in retained_ledgers
        ):
            raise HelperSpoolError(
                "helper reconciliation found an undeclared residual epoch")

    _verify_retained_ledgers(spool, cohort["sources"].values())

    # Every canonical and residual was revalidated as one cohort above. Finish
    # an interrupted cleanup idempotently; the cohort/markers remain forever.
    for path, expected_identity, _digest in sorted(
            residuals, key=lambda item: item[0].name):
        _verify_optional_identity(
            path, expected_identity, "helper reconciliation residual")
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        _fsync_directory(spool)
    _fsync_directory(spool)
    return outcomes


def cleanup_verified_helper_spools(
    spool_directory: str | os.PathLike[str],
    *,
    session_id: str,
    plans: Iterable[HelperSpoolSourcePlan],
    canonical_sha256: Mapping[str, str],
) -> dict[str, str]:
    """Durably mark evidence, then remove only clean redundant PCM/index.

    Callers must already have verified every canonical channel.  This method
    independently rejects incomplete/unclean plans or changed artifacts.  It
    keeps helper ledgers plus one small reconciliation marker per source.

    It also independently rejects a session whose own capture_align_trace
    proves ``AudioTimeline.align()`` altered real audio (WP-C1 Part D; see
    ``_require_clean_capture_align_trace``) -- wire-level completeness and
    clean-seal evidence (the ``complete``/``clean`` check just above) cannot
    see that, which is exactly how the 17 Aug 2026 incident's own evidence
    was destroyed before it could be root-caused.
    """

    spool = Path(spool_directory)
    _require_safe_directory(spool, "helper-spool directory")
    plan_list = list(plans)
    if not plan_list or any(
        not plan.complete or any(not epoch.clean for epoch in plan.epochs)
        for plan in plan_list
    ):
        raise HelperSpoolError(
            "helper spool cleanup requires complete clean evidence")
    _require_clean_capture_align_trace(spool, plan_list)
    for plan in plan_list:
        if plan.session_id != session_id:
            raise HelperSpoolError("cleanup plan session mismatch")
        if plan.source not in canonical_sha256:
            raise HelperSpoolError("cleanup is missing a canonical digest")
        verify_plan_artifacts_unchanged(plan)

    plan_list.sort(key=lambda plan: plan.source)
    plan_sources = {plan.source for plan in plan_list}
    artifact_sources = {
        source
        for name in os.listdir(spool)
        for source in _SOURCE_NAMES
        if name.startswith(f"{source}-epoch-")
    }
    if artifact_sources - plan_sources:
        raise HelperSpoolError(
            "helper spool cleanup refuses a source subset while peer "
            "artifacts exist")
    origins = {plan.origin_capture_time_100ns for plan in plan_list}
    if len(origins) != 1:
        raise HelperSpoolError(
            "helper spool cleanup plans do not share one capture origin")
    shared_origin = next(iter(origins))
    expected_sources = sorted(plan_sources)
    cohort_id = str(uuid.uuid4())
    deletion_rows: list[
        tuple[Path, RegularFileIdentity, str, str, str]
    ] = []
    cohort_sources: dict[str, dict[str, Any]] = {}
    for plan in plan_list:
        canonical_digest = _validated_digest(
            canonical_sha256[plan.source], "canonical PCM")
        actual_canonical_digest = hash_regular_file(
            spool.parent / f"{plan.source}.pcm",
            expected_size=plan.sample_count * SAMPLE_BYTES,
        )
        if actual_canonical_digest != canonical_digest:
            raise HelperSpoolError(
                "canonical PCM changed before cohort publication")
        artifacts = []
        ledgers = []
        for epoch in plan.epochs:
            if epoch.index_identity is None or epoch.index_sha256 is None:
                raise HelperSpoolError("clean helper spool is missing its index")
            if epoch.ledger_identity is None or epoch.ledger_sha256 is None:
                raise HelperSpoolError("clean helper spool is missing its retained ledger")
            ledgers.append({
                "path": epoch.ledger_path.name,
                "identity": _identity_payload(epoch.ledger_identity),
                "sha256": epoch.ledger_sha256,
            })
            pcm_digest = _validated_digest(epoch.sha256, "PCM spool")
            index_digest = _validated_digest(
                epoch.index_sha256, "frame-index spool")
            for path, identity, kind, digest, label in (
                (epoch.pcm_path, epoch.pcm_identity, "pcm", pcm_digest,
                 "PCM spool"),
                (epoch.index_path, epoch.index_identity, "index", index_digest,
                 "frame-index spool"),
            ):
                opened = _open_regular_descriptor(path, label)
                assert opened is not None
                descriptor, actual = opened
                os.close(descriptor)
                if actual != identity:
                    raise HelperSpoolError(f"{label} changed before cleanup")
                artifacts.append({
                    "path": path.name,
                    "kind": kind,
                    "identity": _identity_payload(identity),
                    "sha256": digest,
                })
                deletion_rows.append(
                    (path, identity, digest, plan.source, label))
        cohort_sources[plan.source] = {
            "stream_epochs": list(plan.stream_epochs),
            "sample_count": plan.sample_count,
            "canonical_sha256": canonical_digest,
            "deletion_artifacts": artifacts,
            "retained_ledgers": ledgers,
        }

    # Publish every source marker first. Each marker is independently durable
    # but explicitly unusable without the cohort id it names.
    markers: dict[str, str] = {}
    for plan in plan_list:
        source_row = cohort_sources[plan.source]
        marker_path = spool / f"{plan.source}-reconciled.json"
        _atomic_write_json(marker_path, {
            "schema_version": _RECONCILIATION_MARKER_SCHEMA,
            "cohort_id": cohort_id,
            "session_id": session_id,
            "source": plan.source,
            "expected_sources": expected_sources,
            "shared_origin_capture_time_100ns": shared_origin,
            "stream_epochs": source_row["stream_epochs"],
            "sample_count": source_row["sample_count"],
            "canonical_sha256": source_row["canonical_sha256"],
            "cleanup": "canonical_verified_before_redundant_spool_removal",
        })
        markers[plan.source] = marker_path.name

    # This single cohort is the crash boundary. It binds both canonical files
    # and every deletion identity before any redundant byte can be unlinked.
    _atomic_write_json(spool / RECONCILIATION_COHORT_NAME, {
        "schema_version": _RECONCILIATION_COHORT_SCHEMA,
        "kind": _RECONCILIATION_KIND,
        "cohort_id": cohort_id,
        "session_id": session_id,
        "expected_sources": expected_sources,
        "shared_origin_capture_time_100ns": shared_origin,
        "sources": cohort_sources,
    })
    _verify_retained_ledgers(spool, cohort_sources.values())

    # All authority publications are now directory-durable. Unlink each exact
    # validated artifact and fsync the directory so every crash prefix is a
    # valid residual subset of the durable cohort inventory.
    for path, expected, _digest, _source, label in sorted(
            deletion_rows, key=lambda item: item[0].name):
        _verify_optional_identity(path, expected, label)
        os.unlink(path)
        _fsync_directory(spool)
    _fsync_directory(spool)
    return markers


__all__ = [
    "HelperSpoolEpoch",
    "HelperSpoolEpochInspection",
    "HelperSpoolError",
    "HelperSpoolFrame",
    "HelperSpoolReconstruction",
    "HelperSpoolSegment",
    "HelperSpoolSourcePlan",
    "RECONCILIATION_COHORT_NAME",
    "cleanup_verified_helper_spools",
    "compare_helper_spool_plan",
    "hash_helper_spool_plan",
    "hash_regular_file",
    "inspect_helper_spool_epoch",
    "iter_helper_spool_plan",
    "load_helper_spool_epoch",
    "plan_helper_spool_source",
    "reconcile_verified_helper_cohort",
    "reconciliation_cohort_sources",
    "reconciliation_marker_expected_sources",
    "reconstruct_helper_spool_source",
    "verify_plan_artifacts_unchanged",
]
