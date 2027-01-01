"""VAD-rejected-audio recovery at Stop -- item #42, plan 16 (2026-08-19) §4,
work packages WP-VM1 (candidate selection), WP-VM2 (recovery decode), WP-VM3
(new-file output).

**This is a Stop-time (post-meeting) recovery pass over audio the LIVE
finalize gate already rejected -- never a change to the live gate itself.**
The live VAD gate (`vad_silero.py` / `main.py`'s `audio_gate.get("accepted")`
check) stays byte-identical, always; nothing in this module is reachable
from the live decode path. The audio itself is not "lost" when the gate
rejects it -- decisions 45/48 already mean the whole session's raw audio is
captured unconditionally regardless of any VAD decision (mic.pcm/system.pcm/
audio.wav), so a rejected span's bytes are still on disk; `asr_drops.jsonl`
(`asr_diagnostics.build_drop_record`) already records the exact
`audio_start_s`/`audio_end_s` offsets plus VAD rejection evidence
(`vad_silero.rejection_evidence`: a threshold-ladder near-miss, dbfs,
zero_ratio, peak) for every rejection. Nothing reads that evidence back to
act on it today -- that is the gap this module closes.

THE NON-NEGOTIABLE DESIGN CONSTRAINT (plan §4.4, restated here because it is
the single most important property of this file): a recovery candidate goes
through the SAME, complete, UNMODIFIED safety ladder every other final
decode candidate goes through (`StreamingSTT._sanitize_final_candidate`, via
`StreamingSTT.decode_with_forced_language`). No new, weaker acceptance gate
is introduced anywhere in this path. This project already tried and
reverted a more-permissive gate once (`docs/CONTRACTS.md`'s "OR-ing the
energy gate back in" note) and paid for it in confident phantom
transcriptions on captured silence (`MALBIT_SLEEP_GAP_SEC`'s "13 confident
phantoms" finding). "Never drop anything" is not free -- see plan §4.4 for
the full argument. This module's own pre-filter (`select_recovery_
candidates`) exists specifically to avoid repeating that mistake: it only
proposes gate-path rejections that show independent, VAD-native evidence of
being a near-miss, and even then the recovery decode can still reject the
candidate exactly as a live decode would.

Recovery is disabled until requested:
  * `MALBIT_VAD_RECOVERY` -- master switch. `run()` (this module's one
    top-level entry point) checks this itself and no-ops when off --
    defense in depth, matching `archive_regen.archive_regen_enabled()`'s
    own convention; a caller forgetting to check the flag can never cause
    real work to happen.


Never touches `transcript.txt` or `utterances.jsonl` -- this module does
not import a name that could write either one. It only ever reads them
(read-only) and writes two NEW files: `recovered_utterances.jsonl` and
`transcript_recovered.txt`. `sidecar/tests/test_vad_recovery.py` pins this
with a real byte-identical-before/after assertion, not merely this
docstring.
"""
from __future__ import annotations

import datetime as _datetime
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import threading
import uuid

import asr_diagnostics


class VadRecoveryError(RuntimeError):
    """The VAD recovery pass could not prove a safe, bounded result."""


class VadRecoverySourceChanged(VadRecoveryError):
    """The exact admitted VAD-recovery authority changed before publication."""


class VadRecoveryNotEligible(VadRecoveryError):
    """The session no longer promises VAD-recovery work."""


class VadRecoveryPublicationCorrupt(VadRecoveryError):
    """A durable VAD-recovery generation cannot safely converge."""


class VadRecoveryUnsafePath(VadRecoveryPublicationCorrupt):
    """The supplied session path is not a lexical, no-symlink authority."""


class VadRecoveryRetryable(VadRecoveryError):
    """Transient audio/model infrastructure failed before a proven decision."""


_ALLOWED_CHANNELS = frozenset({"mic", "system"})
_MAX_JSONL_BYTES = 64 * 1024 * 1024
_MAX_JSONL_LINE_BYTES = 64 * 1024
_MAX_JSONL_ROWS = 100_000
_MAX_RECOVERY_CANDIDATES = 4_096
_MAX_AUDIO_OFFSET_SECONDS = 7 * 24 * 60 * 60
_MAX_RECOVERY_SPAN_SECONDS = 120.0
_MAX_DROP_REASON_CHARS = 256
_MAX_RECOVERED_TEXT_CHARS = 32_768
_MAX_TRANSCRIPT_BYTES = 64 * 1024 * 1024
_MAX_OUTPUT_BYTES = 64 * 1024 * 1024
_MAX_UNIX_MS = 253_402_300_799_999
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_RECOVERY_ID_RE = re.compile(r"vadrec-v2:[0-9a-f]{64}")
VAD_TRANSACTION_DIR = ".vad-recovery-publication-v1"
VAD_TRANSACTION_INTENT = "intent.json"
VAD_TRANSACTION_SNAPSHOT = "snapshot"
VAD_QUARANTINE_DIR = ".vad-recovery-publication-corrupt-v1"
_VAD_WORK_RE = re.compile(r"\.vad-recovery-work-[0-9a-f]{32}\Z")
_VAD_INTENT_MAX_BYTES = 4 * 1024 * 1024
_VAD_AUDIO_MAX_BYTES = 18 * 60 * 60 * 16_000 * 2 + 1024 * 1024
_VAD_STATE_MAX_BYTES = 4 * 1024 * 1024
_VAD_ORPHAN_SCAN_LIMIT = 32
_VAD_OUTPUT_NAMES = (
    "recovered_utterances.jsonl",
    "transcript_recovered.txt",
)
_VAD_COMPUTE_CWD_LOCK = threading.RLock()


@dataclass(frozen=True, slots=True)
class _JsonlRecord:
    row: dict
    ordinal: int
    row_sha256: str


def _file_identity(metadata: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _publication_inode_identity(metadata: os.stat_result) -> tuple[int, ...]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_nlink,
        metadata.st_uid,
    )


def _lexical_session_path(session_dir: str | os.PathLike[str]) -> Path:
    """Return an absolute lexical path without resolving any filesystem alias."""
    try:
        raw = os.fspath(session_dir)
    except (TypeError, ValueError) as exc:
        raise VadRecoveryUnsafePath("VAD recovery session path is invalid") from exc
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise VadRecoveryUnsafePath("VAD recovery session path is invalid")
    supplied = Path(raw)
    if ".." in supplied.parts:
        raise VadRecoveryUnsafePath("VAD recovery session path may not contain '..'")
    session_path = Path(os.path.abspath(raw))
    if session_path == Path(session_path.anchor) or not session_path.name:
        raise VadRecoveryUnsafePath("VAD recovery session path is not a session")
    return session_path


def _open_directory_path_no_follow(session_dir: str | os.PathLike[str]) -> tuple[Path, int]:
    """Open every path component by descriptor without following symlinks."""
    session_path = _lexical_session_path(session_dir)
    flags = _tx_directory_flags()
    try:
        descriptor = os.open(session_path.anchor, flags)
    except OSError as exc:
        raise VadRecoveryUnsafePath("VAD recovery path root is unavailable") from exc
    try:
        for component in session_path.parts[1:]:
            try:
                child = os.open(component, flags, dir_fd=descriptor)
            except OSError as exc:
                raise VadRecoveryUnsafePath(
                    "VAD recovery session path contains an unavailable or symlink component"
                ) from exc
            os.close(descriptor)
            descriptor = child
        opened = os.fstat(descriptor)
        if not stat.S_ISDIR(opened.st_mode):
            raise VadRecoveryUnsafePath(
                "VAD recovery session path is not a directory"
            )
        return session_path, descriptor
    except BaseException:
        os.close(descriptor)
        raise


def validated_session_path(session_dir: str | os.PathLike[str]) -> Path:
    """Validate a session path without following a session or parent symlink."""
    if os.fspath(session_dir) == ".":
        raise VadRecoveryUnsafePath("VAD recovery session path is not a session")
    session_path, descriptor = _open_directory_path_no_follow(session_dir)
    os.close(descriptor)
    return session_path


def _open_session_directory(session_dir: str) -> tuple[Path, int, tuple[int, int]]:
    """Anchor all VAD-recovery I/O to one no-symlink directory descriptor."""
    session_path, descriptor = _open_directory_path_no_follow(session_dir)
    opened = os.fstat(descriptor)
    identity = (opened.st_dev, opened.st_ino)
    return session_path, descriptor, identity


def _verify_session_directory(
    session_path: Path, descriptor: int, identity: tuple[int, int]
) -> None:
    current_descriptor = -1
    try:
        try:
            opened = os.fstat(descriptor)
            _current_path, current_descriptor = _open_directory_path_no_follow(
                session_path
            )
            current = os.fstat(current_descriptor)
        except (OSError, VadRecoveryUnsafePath) as exc:
            raise VadRecoveryError("VAD recovery session directory changed") from exc
        if (
            not stat.S_ISDIR(opened.st_mode)
            or not stat.S_ISDIR(current.st_mode)
            or (opened.st_dev, opened.st_ino) != identity
            or (current.st_dev, current.st_ino) != identity
        ):
            raise VadRecoveryError("VAD recovery session directory identity changed")
    finally:
        if current_descriptor >= 0:
            os.close(current_descriptor)


def _strict_jsonl_rows_at(
    directory_descriptor: int,
    filename: str,
    *,
    required: bool,
) -> list[_JsonlRecord]:
    """Read one bounded private regular JSONL file without following paths."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(filename, flags, dir_fd=directory_descriptor)
    except FileNotFoundError:
        if required:
            raise VadRecoveryError(f"required VAD recovery input is missing: {filename}")
        return []
    except OSError as exc:
        raise VadRecoveryError(f"VAD recovery input is unreadable: {filename}") from exc

    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_size > _MAX_JSONL_BYTES
        ):
            raise VadRecoveryError(f"VAD recovery input is unsafe or oversized: {filename}")
        data = bytearray()
        while True:
            chunk = os.read(descriptor, min(1024 * 1024, _MAX_JSONL_BYTES + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > _MAX_JSONL_BYTES:
                raise VadRecoveryError(f"VAD recovery input is oversized: {filename}")
        after = os.fstat(descriptor)
        try:
            path_metadata = os.stat(
                filename, dir_fd=directory_descriptor, follow_symlinks=False
            )
        except OSError as exc:
            raise VadRecoveryError(f"VAD recovery input changed: {filename}") from exc
        if (
            _file_identity(before) != _file_identity(after)
            or (after.st_dev, after.st_ino) != (path_metadata.st_dev, path_metadata.st_ino)
            or not stat.S_ISREG(path_metadata.st_mode)
            or path_metadata.st_nlink != 1
            or len(data) != after.st_size
        ):
            raise VadRecoveryError(f"VAD recovery input changed: {filename}")
    finally:
        os.close(descriptor)

    if data and not data.endswith(b"\n"):
        raise VadRecoveryError(f"VAD recovery JSONL has an incomplete tail: {filename}")
    raw_lines = bytes(data).splitlines()
    if len(raw_lines) > _MAX_JSONL_ROWS:
        raise VadRecoveryError(f"VAD recovery JSONL has too many rows: {filename}")

    records: list[_JsonlRecord] = []
    for ordinal, raw_line in enumerate(raw_lines, 1):
        if not raw_line or len(raw_line) > _MAX_JSONL_LINE_BYTES:
            raise VadRecoveryError(f"VAD recovery JSONL row is invalid: {filename}")
        try:
            text = raw_line.decode("utf-8", errors="strict")
            row = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
            raise VadRecoveryError(f"VAD recovery JSONL is malformed: {filename}") from exc
        if not isinstance(row, dict):
            raise VadRecoveryError(f"VAD recovery JSONL row is not an object: {filename}")
        records.append(
            _JsonlRecord(
                row=row,
                ordinal=ordinal,
                row_sha256=hashlib.sha256(raw_line).hexdigest(),
            )
        )
    return records


def _read_regular_text_at(
    directory_descriptor: int,
    filename: str,
    *,
    required: bool,
    maximum_bytes: int,
) -> str:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(filename, flags, dir_fd=directory_descriptor)
    except FileNotFoundError:
        if required:
            raise VadRecoveryError(f"required VAD recovery input is missing: {filename}")
        return ""
    except OSError as exc:
        raise VadRecoveryError(f"VAD recovery input is unreadable: {filename}") from exc
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_size > maximum_bytes
        ):
            raise VadRecoveryError(f"VAD recovery input is unsafe or oversized: {filename}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(descriptor, min(1024 * 1024, maximum_bytes + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > maximum_bytes:
                raise VadRecoveryError(f"VAD recovery input is oversized: {filename}")
        after = os.fstat(descriptor)
        current = os.stat(filename, dir_fd=directory_descriptor, follow_symlinks=False)
        if (
            _file_identity(before) != _file_identity(after)
            or (after.st_dev, after.st_ino) != (current.st_dev, current.st_ino)
            or not stat.S_ISREG(current.st_mode)
            or current.st_nlink != 1
            or total != after.st_size
        ):
            raise VadRecoveryError(f"VAD recovery input changed: {filename}")
        try:
            return b"".join(chunks).decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise VadRecoveryError(f"VAD recovery input is not UTF-8: {filename}") from exc
    except OSError as exc:
        raise VadRecoveryError(f"VAD recovery input changed: {filename}") from exc
    finally:
        os.close(descriptor)


def _bounded_number(
    value,
    field: str,
    *,
    minimum: float,
    maximum: float,
) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise VadRecoveryError(f"VAD recovery {field} must be a finite number")
    number = float(value)
    if number < minimum or number > maximum:
        raise VadRecoveryError(f"VAD recovery {field} is out of bounds")
    return number


def _bounded_string(value, field: str, *, maximum: int, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or len(value) > maximum or (not allow_empty and not value):
        raise VadRecoveryError(f"VAD recovery {field} is invalid")
    return value


# ---------------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------------

def vad_recovery_enabled(env: dict | None = None) -> bool:
    """The MALBIT_VAD_RECOVERY master flag (default "0", off). Mirrors
    `archive_regen.archive_regen_enabled()`'s exact truthy-parsing idiom so
    the two off-by-default features read identically in config/logs. This
    is the ONE flag `run()` checks before any real work (candidate
    selection is cheap/pure and does not itself gate on this, matching
    `archive_regen.assess_session`'s own flag-agnostic-pure-function
    convention -- but `run()`, the only entry point meant to be wired into
    a scheduler, always re-checks it itself rather than trusting the
    caller alone)."""
    from config import saved_post_job_preference

    key = "MALBIT_VAD_RECOVERY"
    return (env.get(key) if env is not None else saved_post_job_preference(key)) == "1"




# ---------------------------------------------------------------------------
# WP-VM1 -- recovery candidate selection
# ---------------------------------------------------------------------------

# Only gate-path rejections are ever candidates: audio Whisper NEVER saw.
# A "degenerate"/"hallucination"/"prompt_echo"/etc. drop already reached
# Whisper once and was correctly rejected post-decode -- recovering those is
# a different question (item #38's territory, explicitly out of scope here;
# plan §4.5).
_GATE_DROP_PREFIX = "audio_gate:"

# WP-VM1 pre-filter, threshold 1 of 2 -- capture-hole exclusion.
#
# Item 0's zero-stuffing capture holes read back as long runs of EXACTLY
# zero PCM samples. `zero_ratio` (`vad_silero.rejection_evidence`) is
# `asr_diagnostics`'s own documented "capture-hole fingerprint" -- the field
# that lets a reader tell "the gate correctly rejected a digital-silence
# hole" apart from "the gate wrongly rejected real speech" using the same
# journal row. 0.97 is a conservative, deliberately generous placeholder
# (it excludes only near-certain silence, erring toward including a
# marginal span rather than discarding real speech) -- NOT a calibrated
# constant. Real precision/recall calibration against human-labeled
# rejected spans is WP-VM5 (plan §4.6/§7), which is explicitly NOT part of
# this work package. TODO(WP-VM5): replace with a measured threshold once
# that human-labeled evaluation exists.
ZERO_RATIO_SILENCE_THRESHOLD = 0.97

# WP-VM1 pre-filter, threshold 2 of 2 -- near-miss requirement.
#
# `vad_speech_sec_t015`/`vad_speech_sec_t005` are the threshold-ladder
# near-miss seconds: the SAME audio re-evaluated at looser Silero
# thresholds (0.15, 0.05) than the live 0.30 gate. A span that credits
# nothing even at 0.05 gave the live gate no reason to hesitate at all --
# recovering it would be exactly the "never drop anything" mistake plan
# §4.4 warns against repeating. Requiring some positive near-miss credit
# (at either rung) is a real, evidence-based inclusion filter, not merely a
# sort preference -- a candidate with zero near-miss credit is excluded
# outright. Like the zero_ratio threshold above, this is a conservative
# starting point pending WP-VM5's real measurement, not a calibrated value.
MIN_NEAR_MISS_SEC = 0.0


def _drop_id(
    channel: str,
    audio_start_s: float,
    audio_end_s: float,
    *,
    row_sha256: str,
) -> str:
    """Bind identity to the exact journal row, not rounded timestamps."""
    if channel not in _ALLOWED_CHANNELS or _SHA256_RE.fullmatch(row_sha256) is None:
        raise VadRecoveryError("VAD recovery drop identity is invalid")
    payload = json.dumps(
        {
            "channel": channel,
            "end": audio_end_s,
            "row_sha256": row_sha256,
            "start": audio_start_s,
            "version": 2,
        },
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "vadrec-v2:" + hashlib.sha256(payload).hexdigest()


def select_recovery_candidates(session_dir: str) -> list[dict]:
    """WP-VM1: reads `<session_dir>/asr_drops.jsonl` and returns the subset
    of gate-path rejections worth a second, offline decode attempt.

    A missing journal means there were no recorded drops. Any present but
    malformed, unsafe, or unbounded journal fails closed. Order is not
    itself meaningful to the safety story, but candidates are sorted with
    the strongest near-miss evidence first (then by audio_start_s) purely
    so a caller that wants to work through a bounded budget of candidates
    processes the most-promising ones first.

    Each returned dict carries the fields `decode_recovery_candidate` needs
    (channel, audio_start_s, audio_end_s, recovery_source_drop) plus the
    rejection evidence, retained for provenance/debugging."""
    session_path, directory_descriptor, directory_identity = (
        _open_session_directory(session_dir)
    )
    try:
        records = _strict_jsonl_rows_at(
            directory_descriptor, asr_diagnostics.JOURNAL_NAME, required=False
        )
        _verify_session_directory(
            session_path, directory_descriptor, directory_identity
        )
    finally:
        os.close(directory_descriptor)

    candidates_by_id: dict[str, dict] = {}
    for record in records:
        row = record.row
        try:
            drop_reason = _bounded_string(
                row.get("drop_reason"),
                "drop_reason",
                maximum=_MAX_DROP_REASON_CHARS,
            )
            if not drop_reason.startswith(_GATE_DROP_PREFIX):
                continue

            zero_ratio = row.get("zero_ratio")
            if zero_ratio is not None:
                zero_ratio = _bounded_number(
                    zero_ratio, "zero_ratio", minimum=0.0, maximum=1.0
                )
            if zero_ratio is not None and zero_ratio >= ZERO_RATIO_SILENCE_THRESHOLD:
                continue  # capture-hole silence -- correctly excluded

            t015 = _bounded_number(
                row.get("vad_speech_sec_t015"),
                "vad_speech_sec_t015",
                minimum=0.0,
                maximum=_MAX_RECOVERY_SPAN_SECONDS,
            )
            t005 = _bounded_number(
                row.get("vad_speech_sec_t005"),
                "vad_speech_sec_t005",
                minimum=0.0,
                maximum=_MAX_RECOVERY_SPAN_SECONDS,
            )
            near_miss = max(
                t015,
                t005,
            )
            if near_miss <= MIN_NEAR_MISS_SEC:
                continue  # no evidence the live gate came close to accepting

            audio_start_s = _bounded_number(
                row.get("audio_start_s"),
                "audio_start_s",
                minimum=0.0,
                maximum=_MAX_AUDIO_OFFSET_SECONDS,
            )
            audio_end_s = _bounded_number(
                row.get("audio_end_s"),
                "audio_end_s",
                minimum=0.0,
                maximum=_MAX_AUDIO_OFFSET_SECONDS,
            )
            if (
                audio_end_s <= audio_start_s
                or audio_end_s - audio_start_s > _MAX_RECOVERY_SPAN_SECONDS
            ):
                raise VadRecoveryError("VAD recovery audio span is invalid")
            channel = row.get("channel") or "mic"
            if channel not in _ALLOWED_CHANNELS:
                raise VadRecoveryError("VAD recovery channel is invalid")
            candidate = {
                "channel": channel,
                "drop_reason": drop_reason,
                "audio_start_s": audio_start_s,
                "audio_end_s": audio_end_s,
                "recorded_unix_ms": row.get("recorded_unix_ms"),
                "zero_ratio": zero_ratio,
                "vad_speech_sec_t015": t015,
                "vad_speech_sec_t005": t005,
                "near_miss_sec": near_miss,
                "silero_speech_sec": row.get("silero_speech_sec"),
                "dbfs": row.get("dbfs"),
                "peak": row.get("peak"),
                "recovery_source_drop": _drop_id(
                    channel,
                    audio_start_s,
                    audio_end_s,
                    row_sha256=record.row_sha256,
                ),
            }
            source_id = candidate["recovery_source_drop"]
            prior = candidates_by_id.get(source_id)
            if prior is not None and prior != candidate:
                raise VadRecoveryError("VAD recovery source identity collided")
            candidates_by_id[source_id] = candidate
        except VadRecoveryError:
            raise
        except (TypeError, ValueError, OverflowError) as exc:
            raise VadRecoveryError("VAD recovery drop row is invalid") from exc
        if len(candidates_by_id) > _MAX_RECOVERY_CANDIDATES:
            raise VadRecoveryError("VAD recovery candidate count exceeds its bound")

    candidates = list(candidates_by_id.values())
    candidates.sort(key=lambda c: (-c["near_miss_sec"], c["audio_start_s"]))
    return candidates


# ---------------------------------------------------------------------------
# WP-VM2 -- recovery decode
# ---------------------------------------------------------------------------

def build_stt_engine(term_engine=None):
    """Real, HEAVY constructor -- production / manual-verification only,
    never called by this module's own automated tests (every test injects
    a fake `stt_engine`, matching `archive_regen.build_stt_engine`'s own
    testing note).

    Loads `stt.MODEL_REPO` -- the SAME model the LIVE pipeline uses for a
    final decode (whisper-large-v3-turbo) -- deliberately NOT `archive_
    regen.LARGE_V3_MODEL_REPO`'s upgraded full large-v3. This pass asks
    "would the production decoder have kept this audio", not "would a
    bigger model do better on it" -- the latter is a different, unrelated
    question this item does not attempt (plan §4 never proposes a model
    change; item #52's territory, if anything, and not this one either)."""
    from stt import StreamingSTT, MODEL_REPO

    return StreamingSTT(
        model_repo=MODEL_REPO,
        whisper_prompt=term_engine.get_whisper_prompt() if term_engine else "",
        debug=False,
        term_engine=term_engine,
    )


_KO_SESSION_MIN_ROWS = 3
_KO_SESSION_MIN_SHARE = 0.7
_KO_SESSION_EN_MAX_WORDS = 4


def _session_is_korean_dominant(session_dir) -> bool:
    """Language evidence from the session's own committed rows (lang tags
    only, never text). Any read problem means "no evidence"."""
    try:
        _path, descriptor, _identity = _open_session_directory(str(session_dir))
        try:
            records = _strict_jsonl_rows_at(descriptor, "utterances.jsonl", required=False)
        finally:
            os.close(descriptor)
        langs = [r.row.get("lang") for r in records if r.row.get("lang") in ("ko", "en")]
    except Exception:
        return False
    return len(langs) >= _KO_SESSION_MIN_ROWS and (
        langs.count("ko") / len(langs) >= _KO_SESSION_MIN_SHARE
    )


def _recovered_text_is_invented(text: str, lang: str, korean_session: bool) -> bool:
    """Recovered audio has no live confidence to defend a stock phantom, and an
    English decode of a Korean-dominant session's rejected audio is the
    forced-"en" prompt completion. Both are dropped."""
    from stt import _DANGLING_WORDS, _is_blocklisted, _is_strong_phantom, _squash

    words = _squash(text).split()
    if _is_strong_phantom(text) or _is_blocklisted(" ".join(words), lang):
        return True
    if lang == "en" and 0 < len(words) <= _KO_SESSION_EN_MAX_WORDS and words[-1] in _DANGLING_WORDS:
        return True  # truncated "the key to the" is never a finished utterance
    return (
        korean_session and lang == "en"
        and len(text.split()) <= _KO_SESSION_EN_MAX_WORDS
    )


def decode_recovery_candidate(
    candidate: dict,
    session_dir: str,
    *,
    stt_engine=None,
    term_engine=None,
    load_audio=None,
) -> dict | None:
    """WP-VM2: slice the candidate's audio span from the session's retained
    raw audio and attempt a real decode through the UNMODIFIED safety
    ladder every other final candidate goes through. Returns `None` if the
    ladder rejects it (a candidate that fails the SAME bar every other
    candidate must clear is correctly discarded, not force-kept -- this is
    the load-bearing property of the whole item, see the module docstring)
    or if anything about the attempt fails; never raises.

    `stt_engine` is an explicit, injectable parameter (never constructed
    internally when supplied) so tests can hand this a fake MLX-backed
    instance without ever loading a real model -- matching `archive_regen.
    regenerate_utterances`'s own `stt_engine` parameter. When omitted, a
    real (heavy) engine is built via `build_stt_engine` -- production use
    only; every test in this module's own suite supplies a fake.

    Audio loading reuses `post_job_runner._load_audio_slice` (via the same
    lazy-import `archive_regen.regenerate_utterances` already uses for the
    identical "open this session's audio and slice a span" operation) --
    not a second implementation of channel-resolution/PCM-slicing math.
    `load_audio` is likewise injectable for tests, mirroring `regenerate_
    utterances`'s own `load_audio` parameter.

    Decode language: a recovery candidate carries no prior language tag at
    all (it was never decoded live) -- the same "no reliable prior signal"
    shape `archive_regen`'s low-trust path already solves for isolated
    audio spans. Reused directly (not reimplemented a second time):
    `archive_regen._dual_decode`, which forces BOTH "ko" and "en" through
    `StreamingSTT.decode_with_forced_language` -- itself built on the exact
    production final-decode settings (greedy temperature=0.0,
    condition_on_previous_text=False) and the shared, unmodified
    `_sanitize_final_candidate` ladder -- and picks between the two
    surviving candidates by content evidence (`archive_regen.
    _pick_dual_candidate`). Returns (text, lang, avg_logprob,
    no_speech_prob), or all-`None` if neither "ko" nor "en" survived its
    own script/safety gate, i.e. correctly discarded."""
    try:
        session_path = Path(session_dir)
        channel = candidate.get("channel") or "mic"
        if channel not in _ALLOWED_CHANNELS:
            raise VadRecoveryError("VAD recovery channel is invalid")
        audio_start_s = candidate.get("audio_start_s")
        audio_end_s = candidate.get("audio_end_s")
        audio_start_s = _bounded_number(
            audio_start_s,
            "audio_start_s",
            minimum=0.0,
            maximum=_MAX_AUDIO_OFFSET_SECONDS,
        )
        audio_end_s = _bounded_number(
            audio_end_s,
            "audio_end_s",
            minimum=0.0,
            maximum=_MAX_AUDIO_OFFSET_SECONDS,
        )
        if (
            audio_end_s <= audio_start_s
            or audio_end_s - audio_start_s > _MAX_RECOVERY_SPAN_SECONDS
        ):
            raise VadRecoveryError("VAD recovery audio span is invalid")
        recovery_source_drop = candidate.get("recovery_source_drop")
        if (
            not isinstance(recovery_source_drop, str)
            or _RECOVERY_ID_RE.fullmatch(recovery_source_drop) is None
        ):
            raise VadRecoveryError("VAD recovery source identity is invalid")

        if load_audio is None:
            from post_job_runner import _load_audio_slice as load_audio
        try:
            audio = load_audio(
                session_path, channel, float(audio_start_s), float(audio_end_s)
            )
        except Exception as exc:
            raise VadRecoveryRetryable(
                "VAD recovery audio snapshot could not be decoded"
            ) from exc
        if audio is None or not len(audio):
            raise VadRecoveryRetryable("VAD recovery audio snapshot is unexpectedly empty")

        if stt_engine is None:
            try:
                stt_engine = build_stt_engine(term_engine)
            except Exception as exc:
                raise VadRecoveryRetryable(
                    "VAD recovery ASR backend could not be initialized"
                ) from exc

        from archive_regen import _dual_decode

        backend_errors: list[BaseException] = []
        original_transcribe = getattr(stt_engine, "_transcribe", None)
        tracking_installed = callable(original_transcribe)
        if tracking_installed:
            def tracked_transcribe(*args, **kwargs):
                try:
                    return original_transcribe(*args, **kwargs)
                except BaseException as exc:
                    backend_errors.append(exc)
                    raise

            stt_engine._transcribe = tracked_transcribe
        try:
            text, lang, avg_logprob, no_speech_prob = _dual_decode(
                stt_engine, audio, prior_lang=None, term_engine=term_engine,
            )
        except Exception as exc:
            raise VadRecoveryRetryable("VAD recovery ASR backend failed") from exc
        finally:
            if tracking_installed:
                stt_engine._transcribe = original_transcribe
        if backend_errors:
            raise VadRecoveryRetryable("VAD recovery ASR backend failed") from backend_errors[0]
        if text is None:
            return None  # the ladder rejected both candidates -- discard
        if _recovered_text_is_invented(
            text, lang, _session_is_korean_dominant(session_path)
        ):
            return None
        text = _bounded_string(
            text, "recovered text", maximum=_MAX_RECOVERED_TEXT_CHARS
        )
        if any(character in text for character in ("\n", "\r", "\x00")):
            raise VadRecoveryError("VAD recovery text contains a line boundary")
        if lang not in {"ko", "en"}:
            raise VadRecoveryError("VAD recovery language is invalid")

        recorded_unix_ms = candidate.get("recorded_unix_ms")
        return {
            "id": "rec_" + recovery_source_drop.replace(":", "_").replace(".", "_"),
            "channel": channel,
            "lang": lang,
            "asr_text": text,
            "mt_text": None,  # recovery is ASR-only -- MT is explicitly out
            "speaker": None,  # no diarization-adjacency signal in this WP
            "recorded_unix_ms": recorded_unix_ms,
            "wall_ts": _wall_ts_from_unix_ms(recorded_unix_ms),
            "audio_start": float(audio_start_s),
            "audio_end": float(audio_end_s),
            "avg_logprob": avg_logprob,
            "no_speech_prob": no_speech_prob,
            "drop_reason": candidate.get("drop_reason"),
            "recovery_source_drop": recovery_source_drop,
            # Deterministic for one exact drop. A wall-clock value here made a
            # crash-before-computed-intent re-decode conflict with itself.
            "recovered_at": _recovered_at_from_unix_ms(recorded_unix_ms),
        }
    except (VadRecoveryError, VadRecoveryRetryable):
        raise
    except Exception as exc:
        raise VadRecoveryRetryable("VAD recovery infrastructure failed") from exc


# ---------------------------------------------------------------------------
# WP-VM3 -- output: new files only, never transcript.txt/utterances.jsonl
# ---------------------------------------------------------------------------

def _utc_now_iso() -> str:
    return _datetime.datetime.now(_datetime.timezone.utc).isoformat()


def _recovered_at_from_unix_ms(unix_ms) -> str:
    try:
        value = int(unix_ms)
        if value < 0 or value > _MAX_UNIX_MS:
            raise ValueError("timestamp outside supported range")
        return _datetime.datetime.fromtimestamp(
            value / 1000.0, tz=_datetime.timezone.utc
        ).isoformat()
    except (TypeError, ValueError, OSError, OverflowError):
        return "1970-01-01T00:00:00+00:00"


def _wall_ts_from_unix_ms(unix_ms) -> str:
    """Approximate wall-clock HH:MM:SS for a recovered candidate, so it can
    be placed chronologically alongside transcript.txt's own `[HH:MM:SS]`
    lines. `recorded_unix_ms` is the moment the LIVE finalize gate logged
    the rejection (`asr_diagnostics.build_drop_record`'s own docstring:
    "log time, not audio time") -- the same kind of wall-clock moment
    `session_recovery.add_transcript`'s `ts` field captures
    (`datetime.now().strftime("%H:%M:%S")` at commit time), so the two are
    directly comparable, not two different clocks. Never raises; an
    unusable value degrades to "00:00:00" (sorts first, does not crash the
    merge)."""
    try:
        dt = _datetime.datetime.fromtimestamp(int(unix_ms) / 1000.0)
        return dt.strftime("%H:%M:%S")
    except (TypeError, ValueError, OSError, OverflowError):
        return "00:00:00"


def _seconds_of_day(ts: str) -> int:
    try:
        h, m, s = (int(part) for part in ts.split(":"))
        return h * 3600 + m * 60 + s
    except (ValueError, AttributeError):
        return 0


def _atomic_write_text_at(directory_descriptor: int, name: str, text: str) -> None:
    """Publish one bounded private regular file without following a temp path."""
    if name not in {_RECOVERED_JOURNAL_NAME, _RECOVERED_TRANSCRIPT_NAME}:
        raise VadRecoveryError("VAD recovery output name is invalid")
    try:
        data = text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise VadRecoveryError("VAD recovery output is not UTF-8") from exc
    if len(data) > _MAX_OUTPUT_BYTES:
        raise VadRecoveryError("VAD recovery output exceeds its bound")
    temporary = f".{name}.{uuid.uuid4().hex}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = -1
    try:
        descriptor = os.open(
            temporary, flags, 0o600, dir_fd=directory_descriptor
        )
        view = memoryview(data)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("short VAD recovery output write")
            view = view[written:]
        os.fsync(descriptor)
        metadata = os.fstat(descriptor)
        staged_identity = _publication_inode_identity(metadata)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_size != len(data)
            or metadata.st_mode & 0o077
        ):
            raise VadRecoveryError("VAD recovery staged output is unsafe")
        os.close(descriptor)
        descriptor = -1
        os.replace(
            temporary,
            name,
            src_dir_fd=directory_descriptor,
            dst_dir_fd=directory_descriptor,
        )
        os.fsync(directory_descriptor)
        current = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
        if (
            not stat.S_ISREG(current.st_mode)
            or current.st_nlink != 1
            or current.st_size != len(data)
            or current.st_mode & 0o077
            or _publication_inode_identity(current) != staged_identity
        ):
            raise VadRecoveryError("VAD recovery published output is unsafe")
    except OSError as exc:
        raise VadRecoveryError("VAD recovery output publication failed") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        try:
            os.unlink(temporary, dir_fd=directory_descriptor)
        except FileNotFoundError:
            pass
        except OSError:
            # The unique private temp cannot be mistaken for a committed file;
            # a later transaction cleanup may remove it by exact identity.
            pass


def _atomic_write_text(path: Path, text: str) -> None:
    """Compatibility wrapper used by focused tests/manual tools."""
    session_path, descriptor, identity = _open_session_directory(str(path.parent))
    try:
        _atomic_write_text_at(descriptor, path.name, text)
        _verify_session_directory(session_path, descriptor, identity)
    finally:
        os.close(descriptor)


_RECOVERED_JOURNAL_NAME = "recovered_utterances.jsonl"
_RECOVERED_TRANSCRIPT_NAME = "transcript_recovered.txt"
_RECOVERED_SPEAKER_MARKER = "[RECOVERED]"


def _load_existing_recovered(directory_descriptor: int) -> list[dict]:
    return [
        record.row
        for record in _strict_jsonl_rows_at(
            directory_descriptor,
            _RECOVERED_JOURNAL_NAME,
            required=False,
        )
    ]


def _merge_recovered_rows(existing: list[dict], new: list[dict]) -> list[dict]:
    """De-duplicate by `recovery_source_drop` (idempotency: re-running with
    the same recovered candidates must never grow the file), then sort
    chronologically by the same wall-clock basis `_wall_ts_from_unix_ms`
    uses, falling back to `audio_start` when `recorded_unix_ms` is
    unavailable."""
    by_id: dict[str, dict] = {}
    for row in existing:
        _validate_recovered_row(row, label="existing")
        key = row.get("recovery_source_drop")
        if not isinstance(key, str) or _RECOVERY_ID_RE.fullmatch(key) is None:
            raise VadRecoveryError("existing VAD recovery identity is invalid")
        if key in by_id and by_id[key] != row:
            raise VadRecoveryError("existing VAD recovery identity conflicts")
        by_id[key] = row
    for row in new:
        _validate_recovered_row(row, label="new")
        key = row.get("recovery_source_drop")
        if not isinstance(key, str) or _RECOVERY_ID_RE.fullmatch(key) is None:
            raise VadRecoveryError("new VAD recovery identity is invalid")
        if key in by_id and by_id[key] != row:
            raise VadRecoveryError("VAD recovery re-decode conflicts with durable output")
        by_id[key] = row
    merged = list(by_id.values())

    def _sort_key(row: dict):
        unix_ms = row.get("recorded_unix_ms")
        if isinstance(unix_ms, (int, float)):
            return (0, unix_ms)
        return (1, float(row.get("audio_start") or 0.0))

    merged.sort(key=_sort_key)
    return merged


def _validate_recovered_row(row: dict, *, label: str) -> None:
    expected = {
        "id",
        "channel",
        "lang",
        "asr_text",
        "mt_text",
        "speaker",
        "recorded_unix_ms",
        "wall_ts",
        "audio_start",
        "audio_end",
        "avg_logprob",
        "no_speech_prob",
        "drop_reason",
        "recovery_source_drop",
        "recovered_at",
    }
    if not isinstance(row, dict) or set(row) != expected:
        raise VadRecoveryError(f"{label} VAD recovery row schema is invalid")
    if (
        row["channel"] not in _ALLOWED_CHANNELS
        or row["lang"] not in {"ko", "en"}
        or row["mt_text"] is not None
        or row["speaker"] is not None
        or not isinstance(row["id"], str)
        or not 0 < len(row["id"]) <= 128
        or any(character in row["id"] for character in ("\n", "\r", "\x00"))
        or not isinstance(row["asr_text"], str)
        or not 0 < len(row["asr_text"]) <= _MAX_RECOVERED_TEXT_CHARS
        or any(character in row["asr_text"] for character in ("\n", "\r", "\x00"))
        or not isinstance(row["wall_ts"], str)
        or re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]", row["wall_ts"])
        is None
        or not isinstance(row["drop_reason"], str)
        or not 0 < len(row["drop_reason"]) <= _MAX_DROP_REASON_CHARS
        or any(character in row["drop_reason"] for character in ("\n", "\r", "\x00"))
        or not isinstance(row["recovered_at"], str)
        or not 0 < len(row["recovered_at"]) <= 64
        or any(character in row["recovered_at"] for character in ("\n", "\r", "\x00"))
        or not isinstance(row["recovery_source_drop"], str)
        or _RECOVERY_ID_RE.fullmatch(row["recovery_source_drop"]) is None
    ):
        raise VadRecoveryError(f"{label} VAD recovery row fields are invalid")
    start = _bounded_number(
        row["audio_start"],
        "audio_start",
        minimum=0.0,
        maximum=_MAX_AUDIO_OFFSET_SECONDS,
    )
    end = _bounded_number(
        row["audio_end"],
        "audio_end",
        minimum=0.0,
        maximum=_MAX_AUDIO_OFFSET_SECONDS,
    )
    if end <= start or end - start > _MAX_RECOVERY_SPAN_SECONDS:
        raise VadRecoveryError(f"{label} VAD recovery audio span is invalid")
    recorded = row["recorded_unix_ms"]
    if recorded is not None:
        _bounded_number(
            recorded,
            "recorded_unix_ms",
            minimum=0.0,
            maximum=float(_MAX_UNIX_MS),
        )
    for field in ("avg_logprob", "no_speech_prob"):
        value = row[field]
        if value is not None:
            _bounded_number(value, field, minimum=-1_000_000.0, maximum=1_000_000.0)
    try:
        encoded = json.dumps(
            row,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise VadRecoveryError(f"{label} VAD recovery row is not canonical") from exc
    if len(encoded) > _MAX_JSONL_LINE_BYTES:
        raise VadRecoveryError(f"{label} VAD recovery row is oversized")


def _render_transcript_recovered(
    transcript_text: str, recovered_rows: list[dict]
) -> str:
    """Build the transcript_recovered.txt PROJECTION: transcript.txt's own
    content (read-only, via the unmodified `summarize.parse_transcript`) plus
    `recovered_rows` inserted at their approximate chronological position,
    each clearly tagged `[RECOVERED]` in the speaker field so a reader can
    tell recovered content from the live record at a glance. Never raises;
    a missing/unreadable transcript.txt degrades to "no original lines"
    rather than blocking the recovered-only view."""
    original_entries: list[dict] = []
    import summarize

    original_entries = summarize.parse_transcript_text(transcript_text)

    items = []
    for index, entry in enumerate(original_entries):
        items.append((_seconds_of_day(entry.get("ts") or ""), 0, index, entry))
    for index, row in enumerate(recovered_rows):
        ts = _wall_ts_from_unix_ms(row.get("recorded_unix_ms"))
        items.append((_seconds_of_day(ts), 1, index, {**row, "ts": ts}))

    # Ties (same second): original lines first, then recovered, each group
    # in its own stable original order -- an approximation (second-level
    # granularity only), sufficient for a reader to locate context; exact
    # sub-second interleaving is not load-bearing for a review pass.
    items.sort(key=lambda item: (item[0], item[1], item[2]))

    lines = [
        "# Malbit VAD-recovery projection -- recovered lines marked "
        f"{_RECOVERED_SPEAKER_MARKER} -- transcript.txt/utterances.jsonl "
        "are never modified by this file",
        "",
    ]
    for _, origin, _, entry in items:
        if origin == 0:
            ts = entry.get("ts") or "00:00:00"
            speaker = entry.get("speaker") or "Unknown"
            lang = entry.get("lang") or "en"
            original = entry.get("original") or ""
            translation = entry.get("translation") or ""
            lines.append(f"[{ts}] {speaker} ({lang}): {original}")
            lines.append(f"    -> {translation}")
        else:
            ts = entry.get("ts") or "00:00:00"
            lang = entry.get("lang") or "en"
            text = entry.get("asr_text") or ""
            if not isinstance(text, str) or any(
                character in text for character in ("\n", "\r", "\x00")
            ):
                raise VadRecoveryError(
                    "VAD recovery projection text contains a line boundary"
                )
            lines.append(f"[{ts}] {_RECOVERED_SPEAKER_MARKER} ({lang}): {text}")
            lines.append("    -> [ASR only -- not translated by the recovery pass]")

    total = 0
    for line in lines:
        total += len(line.encode("utf-8", errors="strict")) + 1
        if total > _MAX_OUTPUT_BYTES:
            raise VadRecoveryError("VAD recovery transcript projection is oversized")
    return "\n".join(lines) + "\n"


def _serialize_recovered_rows(rows: list[dict]) -> bytes:
    parts: list[bytes] = []
    total = 0
    for row in rows:
        raw = (
            json.dumps(
                row,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8", errors="strict")
        total += len(raw)
        if total > _MAX_OUTPUT_BYTES:
            raise VadRecoveryError("VAD recovery journal generation is oversized")
        parts.append(raw)
    return b"".join(parts)


def write_recovered_output(session_dir: str, recovered: list[dict]) -> None:
    """WP-VM3: writes `<session_dir>/recovered_utterances.jsonl` (one row
    per recovery, `decode_recovery_candidate`'s own return shape, keyed by
    `recovery_source_drop`) and `<session_dir>/transcript_recovered.txt`
    (the merged projection). Idempotent: running this twice with the same
    `recovered` list produces byte-identical output (de-duplication is by
    `recovery_source_drop`, not append), and running it again later with a
    growing set of recovered candidates correctly accumulates rather than
    duplicating what is already on disk.

    NEVER touches `transcript.txt` or `utterances.jsonl` -- this function
    only reads them (via `_render_transcript_recovered`'s read-only
    `summarize.parse_transcript` call) and writes the two NEW files above,
    atomically (tmp + os.replace, this codebase's established durable-write
    pattern). Any failure is explicit so the scheduler cannot report a stale
    pre-existing projection as the result of this run. Multi-file generation
    atomicity is supplied by the outer post-job transaction migration."""
    if not isinstance(recovered, list) or len(recovered) > _MAX_RECOVERY_CANDIDATES:
        raise VadRecoveryError("VAD recovery output rows are invalid")
    session_path, directory_descriptor, directory_identity = (
        _open_session_directory(session_dir)
    )
    try:
        existing = _load_existing_recovered(directory_descriptor)
        merged = _merge_recovered_rows(existing, recovered)
        body = _serialize_recovered_rows(merged).decode("utf-8")
        transcript_source = _read_regular_text_at(
            directory_descriptor,
            "transcript.txt",
            required=False,
            maximum_bytes=_MAX_TRANSCRIPT_BYTES,
        )
        transcript_text = _render_transcript_recovered(
            transcript_source, merged
        )
        _verify_session_directory(
            session_path, directory_descriptor, directory_identity
        )
        _atomic_write_text_at(
            directory_descriptor, _RECOVERED_JOURNAL_NAME, body
        )
        _atomic_write_text_at(
            directory_descriptor, _RECOVERED_TRANSCRIPT_NAME, transcript_text
        )
        _verify_session_directory(
            session_path, directory_descriptor, directory_identity
        )
    except (TypeError, ValueError, RecursionError) as exc:
        raise VadRecoveryError("VAD recovery output is not canonical") from exc
    finally:
        os.close(directory_descriptor)


# ---------------------------------------------------------------------------
# Crash-convergent post-job transaction
# ---------------------------------------------------------------------------

def _tx_directory_flags() -> int:
    return (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )


def _tx_directory_identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return (value.st_dev, value.st_ino, value.st_mode, value.st_uid)


def _tx_file_identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
        value.st_nlink,
        value.st_uid,
    )


def _tx_publication_identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_nlink,
        value.st_uid,
    )


def _tx_assert_private_directory(value: os.stat_result, label: str) -> None:
    if (
        not stat.S_ISDIR(value.st_mode)
        or value.st_uid != os.geteuid()
        or value.st_mode & 0o077
        or value.st_nlink < 1
    ):
        raise VadRecoveryPublicationCorrupt(f"{label} is not a private directory")


def _tx_open_private_directory_at(
    parent_descriptor: int, name: str, label: str
) -> tuple[int, tuple[int, int, int, int]]:
    try:
        descriptor = os.open(
            name, _tx_directory_flags(), dir_fd=parent_descriptor
        )
    except OSError as exc:
        raise VadRecoveryPublicationCorrupt(f"{label} is unavailable") from exc
    try:
        metadata = os.fstat(descriptor)
        _tx_assert_private_directory(metadata, label)
        return descriptor, _tx_directory_identity(metadata)
    except BaseException:
        os.close(descriptor)
        raise


def _tx_open_regular_at(
    directory_descriptor: int,
    name: str,
    *,
    maximum_bytes: int,
    required: bool,
) -> tuple[int, tuple[int, ...]] | None:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(name, flags, dir_fd=directory_descriptor)
    except FileNotFoundError:
        if required:
            raise VadRecoveryError(f"required VAD recovery source is missing: {name}")
        return None
    except OSError as exc:
        raise VadRecoveryError(f"VAD recovery source is unavailable: {name}") from exc
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_uid != os.geteuid()
            or metadata.st_size > maximum_bytes
        ):
            raise VadRecoveryError(f"VAD recovery source is unsafe: {name}")
        return descriptor, _tx_file_identity(metadata)
    except BaseException:
        os.close(descriptor)
        raise


def _tx_read_open(
    descriptor: int,
    identity: tuple[int, ...],
    *,
    maximum_bytes: int,
    label: str,
) -> tuple[bytes, str]:
    digest = hashlib.sha256()
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = os.read(descriptor, min(1024 * 1024, maximum_bytes + 1 - total))
        if not chunk:
            break
        total += len(chunk)
        if total > maximum_bytes:
            raise VadRecoveryError(f"{label} is oversized")
        digest.update(chunk)
        chunks.append(chunk)
    current = os.fstat(descriptor)
    if _tx_file_identity(current) != identity or total != current.st_size:
        raise VadRecoverySourceChanged(f"{label} changed while snapshotting")
    return b"".join(chunks), digest.hexdigest()


def _tx_copy_open(
    descriptor: int,
    identity: tuple[int, ...],
    destination_descriptor: int,
    destination_name: str,
    *,
    maximum_bytes: int,
    label: str,
) -> tuple[str, int, tuple[int, ...]]:
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    output = os.open(
        destination_name, flags, 0o600, dir_fd=destination_descriptor
    )
    digest = hashlib.sha256()
    total = 0
    try:
        while True:
            chunk = os.read(
                descriptor, min(1024 * 1024, maximum_bytes + 1 - total)
            )
            if not chunk:
                break
            total += len(chunk)
            if total > maximum_bytes:
                raise VadRecoveryError(f"{label} is oversized")
            digest.update(chunk)
            view = memoryview(chunk)
            while view:
                written = os.write(output, view)
                if written <= 0:
                    raise OSError(f"short write while snapshotting {label}")
                view = view[written:]
        os.fsync(output)
        source_now = os.fstat(descriptor)
        staged = os.fstat(output)
        if (
            _tx_file_identity(source_now) != identity
            or total != source_now.st_size
            or not stat.S_ISREG(staged.st_mode)
            or staged.st_nlink != 1
            or staged.st_uid != os.geteuid()
            or staged.st_mode & 0o077
            or staged.st_size != total
        ):
            raise VadRecoverySourceChanged(f"{label} changed while snapshotting")
        return digest.hexdigest(), total, _tx_file_identity(staged)
    finally:
        os.close(output)


def _tx_write_bytes_at(
    directory_descriptor: int,
    name: str,
    data: bytes,
    *,
    replace: bool,
) -> tuple[int, ...]:
    if (
        not isinstance(name, str)
        or not name
        or "/" in name
        or name in {".", ".."}
        or len(data) > _MAX_OUTPUT_BYTES
    ):
        raise VadRecoveryPublicationCorrupt("VAD recovery staged member is invalid")
    temporary = f".{name}.{uuid.uuid4().hex}.tmp" if replace else name
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor = -1
    try:
        descriptor = os.open(
            temporary, flags, 0o600, dir_fd=directory_descriptor
        )
        view = memoryview(data)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("short VAD recovery transaction write")
            view = view[written:]
        os.fsync(descriptor)
        metadata = os.fstat(descriptor)
        staged_identity = _tx_publication_identity(metadata)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_uid != os.geteuid()
            or metadata.st_mode & 0o077
            or metadata.st_size != len(data)
        ):
            raise VadRecoveryPublicationCorrupt("VAD recovery staged member is unsafe")
        os.close(descriptor)
        descriptor = -1
        if replace:
            os.replace(
                temporary,
                name,
                src_dir_fd=directory_descriptor,
                dst_dir_fd=directory_descriptor,
            )
        os.fsync(directory_descriptor)
        current = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
        if (
            not stat.S_ISREG(current.st_mode)
            or current.st_nlink != 1
            or current.st_uid != os.geteuid()
            or current.st_mode & 0o077
            or current.st_size != len(data)
            or _tx_publication_identity(current) != staged_identity
        ):
            raise VadRecoveryPublicationCorrupt("VAD recovery staged member is unsafe")
        return _tx_publication_identity(current)
    except OSError as exc:
        raise VadRecoveryRetryable(
            "VAD recovery durable transaction write failed"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if replace:
            try:
                os.unlink(temporary, dir_fd=directory_descriptor)
            except FileNotFoundError:
                pass
            except OSError:
                pass


def _tx_read_regular_bytes_at(
    directory_descriptor: int,
    name: str,
    *,
    maximum_bytes: int,
    required: bool,
) -> tuple[bytes, tuple[int, ...], str] | None:
    opened = _tx_open_regular_at(
        directory_descriptor,
        name,
        maximum_bytes=maximum_bytes,
        required=required,
    )
    if opened is None:
        return None
    descriptor, identity = opened
    try:
        raw, digest = _tx_read_open(
            descriptor,
            identity,
            maximum_bytes=maximum_bytes,
            label=name,
        )
        return raw, identity, digest
    finally:
        os.close(descriptor)


def _tx_json_bytes(value: dict) -> bytes:
    try:
        return (
            json.dumps(
                value,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError, UnicodeEncodeError) as exc:
        raise VadRecoveryPublicationCorrupt(
            "VAD recovery intent is not canonical"
        ) from exc


def _tx_validate_identity(value, length: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == length
        and all(type(item) is int and item >= 0 for item in value)
    )


def _tx_validate_intent(value) -> dict:
    if not isinstance(value, dict):
        raise VadRecoveryPublicationCorrupt("VAD recovery intent is invalid")
    required_keys = {
        "version",
        "phase",
        "generation",
        "session_id",
        "directory_identity",
        "transaction_identity",
        "state_authority",
        "sources",
        "originals",
        "outputs",
        "metrics",
    }
    if set(value) != required_keys:
        raise VadRecoveryPublicationCorrupt("VAD recovery intent has unknown fields")
    if (
        value.get("version") != 1
        or value.get("phase") not in {"prepared", "computed"}
        or not isinstance(value.get("generation"), str)
        or re.fullmatch(r"[0-9a-f]{32}", value["generation"]) is None
        or not isinstance(value.get("session_id"), str)
        or not value["session_id"]
        or not _tx_validate_identity(value.get("directory_identity"), 4)
        or not _tx_validate_identity(value.get("transaction_identity"), 4)
    ):
        raise VadRecoveryPublicationCorrupt("VAD recovery intent authority is invalid")
    state_authority = value.get("state_authority")
    if (
        not isinstance(state_authority, dict)
        or set(state_authority) != {
            "session_id", "vad_recovery_status", "channel_sample_counts"
        }
        or state_authority.get("session_id") != value["session_id"]
        or state_authority.get("vad_recovery_status") != "deferred"
        or not isinstance(state_authority.get("channel_sample_counts"), dict)
        or set(state_authority["channel_sample_counts"]) - _ALLOWED_CHANNELS
        or any(
            type(count) is not int or count < 0
            for count in state_authority["channel_sample_counts"].values()
        )
    ):
        raise VadRecoveryPublicationCorrupt("VAD recovery state authority is invalid")
    sources = value.get("sources")
    if not isinstance(sources, dict) or set(sources) - {
        "session.json",
        "asr_drops.jsonl",
        "transcript.txt",
        "recovered_utterances.jsonl",
        "transcript_recovered.txt",
        "mic.pcm",
        "mic.wav",
        "system.pcm",
        "system.wav",
        "audio.wav",
    }:
        raise VadRecoveryPublicationCorrupt("VAD recovery source inventory is invalid")
    required_sources = {"session.json", "asr_drops.jsonl", "transcript.txt"}
    if not required_sources.issubset(sources):
        raise VadRecoveryPublicationCorrupt("VAD recovery source inventory is incomplete")
    for name, item in sources.items():
        if not isinstance(item, dict) or set(item) != {
            "authority_identity", "snapshot_identity", "sha256", "size"
        }:
            raise VadRecoveryPublicationCorrupt(f"VAD recovery source {name} is invalid")
        authority = item["authority_identity"]
        if authority is not None and not _tx_validate_identity(authority, 8):
            raise VadRecoveryPublicationCorrupt(f"VAD recovery source {name} is invalid")
        if (
            not _tx_validate_identity(item["snapshot_identity"], 7)
            or not isinstance(item["sha256"], str)
            or _SHA256_RE.fullmatch(item["sha256"]) is None
            or type(item["size"]) is not int
            or item["size"] < 0
        ):
            raise VadRecoveryPublicationCorrupt(f"VAD recovery source {name} is invalid")
    originals = value.get("originals")
    outputs = value.get("outputs")
    metrics = value.get("metrics")
    if not isinstance(originals, dict) or set(originals) != set(_VAD_OUTPUT_NAMES):
        raise VadRecoveryPublicationCorrupt("VAD recovery originals are invalid")
    if not isinstance(outputs, dict) or set(outputs) != set(_VAD_OUTPUT_NAMES):
        raise VadRecoveryPublicationCorrupt("VAD recovery outputs are invalid")
    if value["phase"] == "prepared":
        if metrics is not None:
            raise VadRecoveryPublicationCorrupt("prepared VAD metrics are not empty")
    elif (
        not isinstance(metrics, dict)
        or set(metrics) != {"candidates", "recovered"}
        or any(type(metrics[field]) is not int for field in metrics)
        or metrics["candidates"] < 0
        or metrics["candidates"] > _MAX_RECOVERY_CANDIDATES
        or metrics["recovered"] < 0
        or metrics["recovered"] > metrics["candidates"]
    ):
        raise VadRecoveryPublicationCorrupt("computed VAD metrics are invalid")
    for name in _VAD_OUTPUT_NAMES:
        original = originals[name]
        source_original = sources.get(name)
        if original is not None:
            if not isinstance(original, dict) or set(original) != {
                "identity", "sha256", "size"
            }:
                raise VadRecoveryPublicationCorrupt("VAD recovery original is invalid")
            authority = source_original.get("authority_identity") if source_original else None
            if (
                source_original is None
                or not _tx_validate_identity(original["identity"], 8)
                or original["identity"] != authority
                or not isinstance(original["sha256"], str)
                or _SHA256_RE.fullmatch(original["sha256"]) is None
                or type(original["size"]) is not int
                or original["size"] < 0
                or original["sha256"] != source_original["sha256"]
                or original["size"] != source_original["size"]
            ):
                raise VadRecoveryPublicationCorrupt(
                    "VAD recovery original binding is invalid"
                )
        elif source_original is not None:
            raise VadRecoveryPublicationCorrupt(
                "VAD recovery original inventory is inconsistent"
            )
        output = outputs[name]
        if value["phase"] == "prepared":
            if output is not None:
                raise VadRecoveryPublicationCorrupt("prepared VAD output is not empty")
        elif (
            not isinstance(output, dict)
            or set(output) != {"identity", "sha256", "size"}
            or not _tx_validate_identity(output.get("identity"), 7)
            or not isinstance(output.get("sha256"), str)
            or _SHA256_RE.fullmatch(output["sha256"]) is None
            or type(output.get("size")) is not int
            or output["size"] < 0
        ):
            raise VadRecoveryPublicationCorrupt("computed VAD output is invalid")
    return value


def _tx_read_intent(transaction_descriptor: int) -> dict:
    opened = _tx_read_regular_bytes_at(
        transaction_descriptor,
        VAD_TRANSACTION_INTENT,
        maximum_bytes=_VAD_INTENT_MAX_BYTES,
        required=True,
    )
    assert opened is not None
    raw, _identity, _digest = opened
    try:
        value = json.loads(raw.decode("utf-8", errors="strict"))
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
        TypeError,
        RecursionError,
    ) as exc:
        raise VadRecoveryPublicationCorrupt("VAD recovery intent is corrupt") from exc
    try:
        return _tx_validate_intent(value)
    except RecursionError as exc:
        raise VadRecoveryPublicationCorrupt("VAD recovery intent is corrupt") from exc


def _tx_write_intent(
    transaction_descriptor: int, intent: dict, *, replace: bool
) -> None:
    _tx_validate_intent(intent)
    raw = _tx_json_bytes(intent)
    if len(raw) > _VAD_INTENT_MAX_BYTES:
        raise VadRecoveryPublicationCorrupt("VAD recovery intent is oversized")
    _tx_write_bytes_at(
        transaction_descriptor,
        VAD_TRANSACTION_INTENT,
        raw,
        replace=replace,
    )


def _tx_state(raw: bytes, session_id: str, expected_status: str) -> dict:
    try:
        state = json.loads(raw.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
        raise VadRecoveryError("VAD recovery session authority is invalid") from exc
    if not isinstance(state, dict) or state.get("session_id") != session_id:
        raise VadRecoveryError("VAD recovery session identity is invalid")
    if (state.get("post_jobs") or {}).get("vad_recovery") != expected_status:
        raise VadRecoveryNotEligible(
            f"VAD recovery is not {expected_status} for this session"
        )
    return state


def _tx_state_authority(state: dict) -> dict:
    counts = state.get("channel_sample_counts") or {}
    if not isinstance(counts, dict):
        raise VadRecoveryError("VAD recovery channel authority is invalid")
    normalized: dict[str, int] = {}
    for channel in _ALLOWED_CHANNELS:
        value = counts.get(channel)
        if value is None:
            continue
        if type(value) is not int or value < 0:
            raise VadRecoveryError("VAD recovery channel authority is invalid")
        normalized[channel] = value
    return {
        "session_id": state["session_id"],
        "vad_recovery_status": (state.get("post_jobs") or {}).get("vad_recovery"),
        "channel_sample_counts": normalized,
    }


def _tx_stat_identity_at(directory_descriptor: int, name: str) -> tuple[int, ...] | None:
    try:
        value = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise VadRecoverySourceChanged(f"VAD recovery authority is unavailable: {name}") from exc
    return _tx_file_identity(value)


def _tx_stat_publication_at(
    directory_descriptor: int, name: str
) -> tuple[int, ...] | None:
    try:
        value = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise VadRecoveryPublicationCorrupt(
            f"VAD recovery output is unavailable: {name}"
        ) from exc
    return _tx_publication_identity(value)


def _tx_audio_choice(
    state: dict, names: set[str], channel: str
) -> str:
    if channel not in _ALLOWED_CHANNELS:
        raise VadRecoveryError("VAD recovery channel is invalid")
    for candidate in (f"{channel}.pcm", f"{channel}.wav"):
        if candidate in names:
            return candidate
    counts = state.get("channel_sample_counts") or {}
    recorded = {
        item
        for item in _ALLOWED_CHANNELS
        if isinstance(counts, dict)
        and type(counts.get(item)) is int
        and counts[item] > 0
    }
    other = "system" if channel == "mic" else "mic"
    if (
        "audio.wav" in names
        and (not recorded or recorded == {channel})
        and not {f"{other}.pcm", f"{other}.wav"} & names
    ):
        return "audio.wav"
    raise VadRecoveryError(f"canonical {channel} audio is unavailable")


def _tx_digest_at(
    directory_descriptor: int, name: str, *, maximum_bytes: int
) -> tuple[str, int, tuple[int, ...]]:
    opened = _tx_open_regular_at(
        directory_descriptor,
        name,
        maximum_bytes=maximum_bytes,
        required=True,
    )
    assert opened is not None
    descriptor, identity = opened
    digest = hashlib.sha256()
    total = 0
    try:
        while True:
            chunk = os.read(
                descriptor, min(1024 * 1024, maximum_bytes + 1 - total)
            )
            if not chunk:
                break
            total += len(chunk)
            if total > maximum_bytes:
                raise VadRecoveryPublicationCorrupt(
                    f"VAD recovery snapshot is oversized: {name}"
                )
            digest.update(chunk)
        after = os.fstat(descriptor)
        current = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
        if (
            _tx_file_identity(after) != identity
            or _tx_file_identity(current) != identity
            or total != after.st_size
        ):
            raise VadRecoveryPublicationCorrupt(
                f"VAD recovery snapshot changed while hashing: {name}"
            )
        return digest.hexdigest(), total, _tx_publication_identity(after)
    finally:
        os.close(descriptor)


def _tx_original_matches(
    directory_descriptor: int, name: str, original: dict | None
) -> bool:
    """Bind an admitted canonical original by exact identity and content."""
    current = _tx_stat_identity_at(directory_descriptor, name)
    if original is None:
        return current is None
    expected = tuple(original["identity"])
    if current != expected:
        return False
    try:
        digest, size, publication_identity = _tx_digest_at(
            directory_descriptor, name, maximum_bytes=_MAX_OUTPUT_BYTES
        )
    except VadRecoveryError:
        return False
    after = _tx_stat_identity_at(directory_descriptor, name)
    return (
        after == expected
        and publication_identity == (
            expected[0], expected[1], expected[2], expected[3],
            expected[4], expected[6], expected[7]
        )
        and digest == original["sha256"]
        and size == original["size"]
    )


def _tx_remove_transaction_at(
    session_descriptor: int,
    name: str,
    *,
    expected_identity: tuple[int, int, int, int] | None = None,
) -> bool:
    try:
        transaction_descriptor, identity = _tx_open_private_directory_at(
            session_descriptor, name, "VAD recovery transaction directory"
        )
    except VadRecoveryPublicationCorrupt:
        return False
    try:
        if expected_identity is not None and identity != expected_identity:
            return False
        allowed_root = set(_VAD_OUTPUT_NAMES) | {
            VAD_TRANSACTION_INTENT,
            VAD_TRANSACTION_SNAPSHOT,
        }
        with os.scandir(transaction_descriptor) as entries:
            root_names = [entry.name for entry in entries]
        if len(root_names) > len(allowed_root) or set(root_names) - allowed_root:
            return False
        try:
            snapshot_descriptor, snapshot_identity = _tx_open_private_directory_at(
                transaction_descriptor,
                VAD_TRANSACTION_SNAPSHOT,
                "VAD recovery snapshot directory",
            )
        except VadRecoveryPublicationCorrupt:
            snapshot_descriptor = -1
            snapshot_identity = None
        if snapshot_descriptor >= 0:
            try:
                allowed_snapshot = {
                    "session.json",
                    "asr_drops.jsonl",
                    "transcript.txt",
                    "recovered_utterances.jsonl",
                    "transcript_recovered.txt",
                    "mic.pcm",
                    "mic.wav",
                    "system.pcm",
                    "system.wav",
                    "audio.wav",
                }
                with os.scandir(snapshot_descriptor) as entries:
                    snapshot_names = [entry.name for entry in entries]
                if (
                    len(snapshot_names) > len(allowed_snapshot)
                    or set(snapshot_names) - allowed_snapshot
                ):
                    return False
                for child in snapshot_names:
                    metadata = os.stat(
                        child,
                        dir_fd=snapshot_descriptor,
                        follow_symlinks=False,
                    )
                    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                        return False
                for child in snapshot_names:
                    os.unlink(child, dir_fd=snapshot_descriptor)
                os.fsync(snapshot_descriptor)
            finally:
                os.close(snapshot_descriptor)
            current_snapshot = os.stat(
                VAD_TRANSACTION_SNAPSHOT,
                dir_fd=transaction_descriptor,
                follow_symlinks=False,
            )
            if _tx_directory_identity(current_snapshot) != snapshot_identity:
                return False
            os.rmdir(VAD_TRANSACTION_SNAPSHOT, dir_fd=transaction_descriptor)
        for child in _VAD_OUTPUT_NAMES + (VAD_TRANSACTION_INTENT,):
            try:
                metadata = os.stat(
                    child, dir_fd=transaction_descriptor, follow_symlinks=False
                )
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                return False
            os.unlink(child, dir_fd=transaction_descriptor)
        os.fsync(transaction_descriptor)
    except OSError:
        return False
    finally:
        os.close(transaction_descriptor)
    try:
        current = os.stat(name, dir_fd=session_descriptor, follow_symlinks=False)
        if _tx_directory_identity(current) != identity:
            return False
        os.rmdir(name, dir_fd=session_descriptor)
        os.fsync(session_descriptor)
        return True
    except OSError:
        return False


def _tx_cleanup_orphan_work(session_descriptor: int) -> None:
    """Bounded cleanup of non-authoritative work dirs after interrupted prepare."""
    work_names: list[str] = []
    with os.scandir(session_descriptor) as entries:
        for entry in entries:
            if _VAD_WORK_RE.fullmatch(entry.name):
                work_names.append(entry.name)
                if len(work_names) > _VAD_ORPHAN_SCAN_LIMIT:
                    raise VadRecoveryPublicationCorrupt(
                        "too many orphan VAD recovery work directories"
                    )
    for name in work_names:
        if not _tx_remove_transaction_at(session_descriptor, name):
            raise VadRecoveryPublicationCorrupt(
                "orphan VAD recovery work directory is unsafe"
            )


def _tx_open_existing_generation(
    session: Path,
) -> tuple[int, tuple[int, int, int, int], dict] | None:
    import session_lifecycle

    with session_lifecycle.artifact_producer(session.name):
        session_path, session_descriptor, _identity = _open_session_directory(
            str(session)
        )
        try:
            try:
                transaction_descriptor, transaction_identity = (
                    _tx_open_private_directory_at(
                        session_descriptor,
                        VAD_TRANSACTION_DIR,
                        "VAD recovery transaction directory",
                    )
                )
            except VadRecoveryPublicationCorrupt as exc:
                try:
                    os.stat(
                        VAD_TRANSACTION_DIR,
                        dir_fd=session_descriptor,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    return None
                raise exc
            try:
                intent = _tx_read_intent(transaction_descriptor)
                owner = _tx_directory_identity(os.fstat(session_descriptor))
                if (
                    intent["session_id"] != session.name
                    or tuple(intent["directory_identity"]) != owner
                    or tuple(intent["transaction_identity"]) != transaction_identity
                ):
                    raise VadRecoveryPublicationCorrupt(
                        "VAD recovery transaction authority changed"
                    )
                _verify_session_directory(
                    session_path,
                    session_descriptor,
                    (owner[0], owner[1]),
                )
                result = transaction_descriptor, transaction_identity, intent
                transaction_descriptor = -1
                return result
            finally:
                if transaction_descriptor >= 0:
                    os.close(transaction_descriptor)
        finally:
            os.close(session_descriptor)


def _tx_copy_or_empty_source(
    opened: tuple[int, tuple[int, ...]] | None,
    snapshot_descriptor: int,
    name: str,
    *,
    maximum_bytes: int,
) -> dict:
    if opened is None:
        snapshot_identity = _tx_write_bytes_at(
            snapshot_descriptor, name, b"", replace=False
        )
        return {
            "authority_identity": None,
            "snapshot_identity": list(snapshot_identity),
            "sha256": hashlib.sha256(b"").hexdigest(),
            "size": 0,
        }
    descriptor, authority_identity = opened
    try:
        digest, size, _exact_snapshot_identity = _tx_copy_open(
            descriptor,
            authority_identity,
            snapshot_descriptor,
            name,
            maximum_bytes=maximum_bytes,
            label=name,
        )
        snapshot_metadata = os.stat(
            name, dir_fd=snapshot_descriptor, follow_symlinks=False
        )
        return {
            "authority_identity": list(authority_identity),
            "snapshot_identity": list(_tx_publication_identity(snapshot_metadata)),
            "sha256": digest,
            "size": size,
        }
    finally:
        os.close(descriptor)


def _tx_existing_original(
    item: dict | None,
) -> dict | None:
    if item is None or item["authority_identity"] is None:
        return None
    exact = item["authority_identity"]
    return {
        "identity": list(exact),
        "sha256": item["sha256"],
        "size": item["size"],
    }


def _tx_prepare_generation(
    session: Path,
) -> tuple[int, tuple[int, int, int, int], dict]:
    """Bind inputs under a short lease, copy/hash outside it, then install intent."""
    existing = _tx_open_existing_generation(session)
    if existing is not None:
        return existing

    import session_lifecycle

    source_descriptors: dict[str, tuple[int, tuple[int, ...]] | None] = {}
    audio_descriptors: dict[str, tuple[int, tuple[int, ...]]] = {}
    work_name = f".vad-recovery-work-{uuid.uuid4().hex}"
    work_descriptor = -1
    snapshot_descriptor = -1
    owner_identity: tuple[int, int, int, int] | None = None
    state: dict | None = None
    state_raw = b""
    state_identity: tuple[int, ...] | None = None
    state_digest = ""
    try:
        with session_lifecycle.artifact_producer(session.name):
            session_path, session_descriptor, _identity = _open_session_directory(
                str(session)
            )
            try:
                owner_identity = _tx_directory_identity(os.fstat(session_descriptor))
                _tx_cleanup_orphan_work(session_descriptor)
                state_opened = _tx_open_regular_at(
                    session_descriptor,
                    "session.json",
                    maximum_bytes=_VAD_STATE_MAX_BYTES,
                    required=True,
                )
                assert state_opened is not None
                state_fd, state_identity = state_opened
                try:
                    state_raw, state_digest = _tx_read_open(
                        state_fd,
                        state_identity,
                        maximum_bytes=_VAD_STATE_MAX_BYTES,
                        label="session.json",
                    )
                finally:
                    os.close(state_fd)
                state = _tx_state(state_raw, session.name, "deferred")
                for name, limit in (
                    ("asr_drops.jsonl", _MAX_JSONL_BYTES),
                    ("transcript.txt", _MAX_TRANSCRIPT_BYTES),
                    ("recovered_utterances.jsonl", _MAX_OUTPUT_BYTES),
                    ("transcript_recovered.txt", _MAX_OUTPUT_BYTES),
                ):
                    source_descriptors[name] = _tx_open_regular_at(
                        session_descriptor,
                        name,
                        maximum_bytes=limit,
                        required=False,
                    )
                for name in (
                    "mic.pcm",
                    "mic.wav",
                    "system.pcm",
                    "system.wav",
                    "audio.wav",
                ):
                    opened = _tx_open_regular_at(
                        session_descriptor,
                        name,
                        maximum_bytes=_VAD_AUDIO_MAX_BYTES,
                        required=False,
                    )
                    if opened is not None:
                        audio_descriptors[name] = opened
                os.mkdir(work_name, 0o700, dir_fd=session_descriptor)
                work_descriptor, work_identity = _tx_open_private_directory_at(
                    session_descriptor,
                    work_name,
                    "VAD recovery work directory",
                )
                os.mkdir(
                    VAD_TRANSACTION_SNAPSHOT,
                    0o700,
                    dir_fd=work_descriptor,
                )
                snapshot_descriptor, _snapshot_identity = (
                    _tx_open_private_directory_at(
                        work_descriptor,
                        VAD_TRANSACTION_SNAPSHOT,
                        "VAD recovery snapshot directory",
                    )
                )
                _verify_session_directory(
                    session_path,
                    session_descriptor,
                    (owner_identity[0], owner_identity[1]),
                )
            finally:
                os.close(session_descriptor)

        assert owner_identity is not None
        assert state is not None
        assert state_identity is not None
        state_snapshot_identity = _tx_write_bytes_at(
            snapshot_descriptor, "session.json", state_raw, replace=False
        )
        sources: dict[str, dict] = {
            "session.json": {
                "authority_identity": list(state_identity),
                "snapshot_identity": list(state_snapshot_identity),
                "sha256": state_digest,
                "size": len(state_raw),
            }
        }
        sources["asr_drops.jsonl"] = _tx_copy_or_empty_source(
            source_descriptors.pop("asr_drops.jsonl"),
            snapshot_descriptor,
            "asr_drops.jsonl",
            maximum_bytes=_MAX_JSONL_BYTES,
        )
        sources["transcript.txt"] = _tx_copy_or_empty_source(
            source_descriptors.pop("transcript.txt"),
            snapshot_descriptor,
            "transcript.txt",
            maximum_bytes=_MAX_TRANSCRIPT_BYTES,
        )

        # Retain ownership in ``source_descriptors`` until each descriptor is
        # handed directly to the helper whose ``finally`` closes it.  Peeking
        # here is load-bearing: a split legacy generation must raise while the
        # one existing descriptor is still reachable by the outer cleanup, and
        # a failure copying the journal must leave the not-yet-consumed
        # projection reachable there too.
        existing_journal = source_descriptors["recovered_utterances.jsonl"]
        existing_projection = source_descriptors["transcript_recovered.txt"]
        if (existing_journal is None) != (existing_projection is None):
            raise VadRecoveryPublicationCorrupt(
                "existing VAD recovery outputs are a split generation"
            )
        if existing_journal is not None and existing_projection is not None:
            sources["recovered_utterances.jsonl"] = _tx_copy_or_empty_source(
                source_descriptors.pop("recovered_utterances.jsonl"),
                snapshot_descriptor,
                "recovered_utterances.jsonl",
                maximum_bytes=_MAX_OUTPUT_BYTES,
            )
            sources["transcript_recovered.txt"] = _tx_copy_or_empty_source(
                source_descriptors.pop("transcript_recovered.txt"),
                snapshot_descriptor,
                "transcript_recovered.txt",
                maximum_bytes=_MAX_OUTPUT_BYTES,
            )

        os.fsync(snapshot_descriptor)
        snapshot_path = session / work_name / VAD_TRANSACTION_SNAPSHOT
        candidates = select_recovery_candidates(str(snapshot_path))
        required_channels = {candidate["channel"] for candidate in candidates}
        available_audio = set(audio_descriptors)
        selected_audio = {
            _tx_audio_choice(state, available_audio, channel)
            for channel in required_channels
        }
        for name in sorted(selected_audio):
            descriptor, identity = audio_descriptors.pop(name)
            try:
                digest, size, _snapshot_exact = _tx_copy_open(
                    descriptor,
                    identity,
                    snapshot_descriptor,
                    name,
                    maximum_bytes=_VAD_AUDIO_MAX_BYTES,
                    label=name,
                )
            finally:
                os.close(descriptor)
            snapshot_metadata = os.stat(
                name, dir_fd=snapshot_descriptor, follow_symlinks=False
            )
            sources[name] = {
                "authority_identity": list(identity),
                "snapshot_identity": list(
                    _tx_publication_identity(snapshot_metadata)
                ),
                "sha256": digest,
                "size": size,
            }
        for descriptor, _identity in audio_descriptors.values():
            os.close(descriptor)
        audio_descriptors.clear()
        os.fsync(snapshot_descriptor)

        if "recovered_utterances.jsonl" in sources:
            existing_rows = _load_existing_recovered(snapshot_descriptor)
            transcript_source = _read_regular_text_at(
                snapshot_descriptor,
                "transcript.txt",
                required=True,
                maximum_bytes=_MAX_TRANSCRIPT_BYTES,
            )
            expected_projection = _render_transcript_recovered(
                transcript_source, existing_rows
            )
            current_projection = _read_regular_text_at(
                snapshot_descriptor,
                "transcript_recovered.txt",
                required=True,
                maximum_bytes=_MAX_OUTPUT_BYTES,
            )
            if current_projection != expected_projection:
                raise VadRecoveryPublicationCorrupt(
                    "existing VAD recovery outputs do not describe one generation"
                )

        intent = {
            "version": 1,
            "phase": "prepared",
            "generation": uuid.uuid4().hex,
            "session_id": session.name,
            "directory_identity": list(owner_identity),
            "transaction_identity": list(work_identity),
            "state_authority": _tx_state_authority(state),
            "sources": sources,
            "originals": {
                "recovered_utterances.jsonl": _tx_existing_original(
                    sources.get("recovered_utterances.jsonl")
                ),
                "transcript_recovered.txt": _tx_existing_original(
                    sources.get("transcript_recovered.txt")
                ),
            },
            "outputs": {name: None for name in _VAD_OUTPUT_NAMES},
            "metrics": None,
        }
        _tx_write_intent(work_descriptor, intent, replace=False)

        with session_lifecycle.artifact_producer(session.name):
            session_path, session_descriptor, _identity = _open_session_directory(
                str(session)
            )
            try:
                if _tx_directory_identity(os.fstat(session_descriptor)) != owner_identity:
                    raise VadRecoverySourceChanged(
                        "VAD recovery session directory changed"
                    )
                current_state = _tx_read_regular_bytes_at(
                    session_descriptor,
                    "session.json",
                    maximum_bytes=_VAD_STATE_MAX_BYTES,
                    required=True,
                )
                assert current_state is not None
                current_state_raw, _current_state_identity, _current_state_digest = current_state
                current_state_value = _tx_state(
                    current_state_raw, session.name, "deferred"
                )
                if _tx_state_authority(current_state_value) != intent["state_authority"]:
                    raise VadRecoverySourceChanged(
                        "VAD recovery session authority changed"
                    )
                for name, item in sources.items():
                    if name in _VAD_OUTPUT_NAMES or name == "session.json":
                        continue
                    current = _tx_stat_identity_at(session_descriptor, name)
                    expected = item["authority_identity"]
                    if current != (tuple(expected) if expected is not None else None):
                        raise VadRecoverySourceChanged(
                            f"VAD recovery source changed: {name}"
                        )
                for name, original in intent["originals"].items():
                    if not _tx_original_matches(
                        session_descriptor, name, original
                    ):
                        raise VadRecoverySourceChanged(
                            f"VAD recovery output changed before admission: {name}"
                        )
                try:
                    os.stat(
                        VAD_TRANSACTION_DIR,
                        dir_fd=session_descriptor,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    pass
                else:
                    raise VadRecoveryPublicationCorrupt(
                        "VAD recovery transaction appeared during admission"
                    )
                os.rename(
                    work_name,
                    VAD_TRANSACTION_DIR,
                    src_dir_fd=session_descriptor,
                    dst_dir_fd=session_descriptor,
                )
                os.fsync(session_descriptor)
                _verify_session_directory(
                    session_path,
                    session_descriptor,
                    (owner_identity[0], owner_identity[1]),
                )
            finally:
                os.close(session_descriptor)
        return work_descriptor, work_identity, intent
    except BaseException:
        if work_descriptor >= 0:
            os.close(work_descriptor)
            work_descriptor = -1
        raise
    finally:
        if snapshot_descriptor >= 0:
            os.close(snapshot_descriptor)
        for opened in source_descriptors.values():
            if opened is not None:
                os.close(opened[0])
        for descriptor, _identity in audio_descriptors.values():
            os.close(descriptor)


def _tx_validate_snapshot(
    transaction_descriptor: int,
    transaction_identity: tuple[int, int, int, int],
    intent: dict,
) -> tuple[int, tuple[int, int, int, int]]:
    if _tx_directory_identity(os.fstat(transaction_descriptor)) != transaction_identity:
        raise VadRecoveryPublicationCorrupt("VAD recovery transaction changed")
    snapshot_descriptor, snapshot_identity = _tx_open_private_directory_at(
        transaction_descriptor,
        VAD_TRANSACTION_SNAPSHOT,
        "VAD recovery snapshot directory",
    )
    try:
        for name, item in intent["sources"].items():
            if name == "session.json":
                limit = _VAD_STATE_MAX_BYTES
            elif name == "asr_drops.jsonl":
                limit = _MAX_JSONL_BYTES
            elif name == "transcript.txt":
                limit = _MAX_TRANSCRIPT_BYTES
            elif name in _VAD_OUTPUT_NAMES:
                limit = _MAX_OUTPUT_BYTES
            else:
                limit = _VAD_AUDIO_MAX_BYTES
            digest, size, current = _tx_digest_at(
                snapshot_descriptor, name, maximum_bytes=limit
            )
            if (
                current != tuple(item["snapshot_identity"])
                or digest != item["sha256"]
                or size != item["size"]
            ):
                raise VadRecoveryPublicationCorrupt(
                    f"VAD recovery snapshot changed: {name}"
                )
        return snapshot_descriptor, snapshot_identity
    except BaseException:
        os.close(snapshot_descriptor)
        raise


def _tx_compute_generation(
    session: Path,
    transaction_descriptor: int,
    transaction_identity: tuple[int, int, int, int],
    intent: dict,
    *,
    stt_engine_factory=None,
    term_engine_factory=None,
    load_audio=None,
) -> dict:
    current = _tx_read_intent(transaction_descriptor)
    if current != intent:
        raise VadRecoveryPublicationCorrupt("VAD recovery intent changed")
    if intent["phase"] == "computed":
        return intent

    snapshot_descriptor, _snapshot_identity = _tx_validate_snapshot(
        transaction_descriptor, transaction_identity, intent
    )
    # Model helpers accept a path rather than a directory descriptor. Keep the
    # descriptor-relative fchdir bridge process-serialized for direct/in-process
    # callers as well as isolated workers; otherwise two sessions can make one
    # another's "." resolve to foreign retained bytes.
    with _VAD_COMPUTE_CWD_LOCK:
        cwd_descriptor = os.open(".", _tx_directory_flags())
        try:
            os.fchdir(snapshot_descriptor)
            snapshot_path = "."
            try:
                candidates = select_recovery_candidates(snapshot_path)
                try:
                    term_engine = term_engine_factory() if term_engine_factory else None
                except Exception as exc:
                    raise VadRecoveryRetryable(
                        "VAD recovery terminology backend could not be initialized"
                    ) from exc
                stt_engine = None
                if candidates:
                    try:
                        stt_engine = (
                            stt_engine_factory(term_engine)
                            if stt_engine_factory
                            else build_stt_engine(term_engine)
                        )
                    except Exception as exc:
                        raise VadRecoveryRetryable(
                            "VAD recovery ASR backend could not be initialized"
                        ) from exc
                recovered: list[dict] = []
                for candidate in candidates:
                    result = decode_recovery_candidate(
                        candidate,
                        snapshot_path,
                        stt_engine=stt_engine,
                        term_engine=term_engine,
                        load_audio=load_audio,
                    )
                    if result is not None:
                        recovered.append(result)

                # Rehash the exact retained snapshot after model work as well. A
                # same-inode/same-size mutation with restored mtime is still caught.
                second_snapshot_descriptor, _second_snapshot_identity = (
                    _tx_validate_snapshot(
                        transaction_descriptor, transaction_identity, intent
                    )
                )
                os.close(second_snapshot_descriptor)
                existing = _load_existing_recovered(snapshot_descriptor)
                merged = _merge_recovered_rows(existing, recovered)
                transcript_source = _read_regular_text_at(
                    snapshot_descriptor,
                    "transcript.txt",
                    required=True,
                    maximum_bytes=_MAX_TRANSCRIPT_BYTES,
                )
            finally:
                os.fchdir(cwd_descriptor)
        finally:
            os.close(cwd_descriptor)
            os.close(snapshot_descriptor)
    try:
        journal_raw = _serialize_recovered_rows(merged)
        transcript_text = _render_transcript_recovered(transcript_source, merged)
        transcript_raw = transcript_text.encode("utf-8", errors="strict")
        if (
            len(journal_raw) > _MAX_OUTPUT_BYTES
            or len(transcript_raw) > _MAX_OUTPUT_BYTES
        ):
            raise VadRecoveryError("VAD recovery computed generation is oversized")
    except VadRecoveryRetryable:
        raise
    except VadRecoveryPublicationCorrupt:
        raise
    except VadRecoveryError as exc:
        raise VadRecoveryPublicationCorrupt(
            "VAD recovery model output failed validation"
        ) from exc
    except (TypeError, ValueError, RecursionError, UnicodeEncodeError) as exc:
        raise VadRecoveryError("VAD recovery computed generation is invalid") from exc
    except Exception as exc:
        raise VadRecoveryRetryable("VAD recovery compute failed") from exc

    journal_identity = _tx_write_bytes_at(
        transaction_descriptor,
        "recovered_utterances.jsonl",
        journal_raw,
        replace=True,
    )
    transcript_identity = _tx_write_bytes_at(
        transaction_descriptor,
        "transcript_recovered.txt",
        transcript_raw,
        replace=True,
    )
    computed = dict(intent)
    computed["phase"] = "computed"
    computed["metrics"] = {
        "candidates": len(candidates),
        "recovered": len(recovered),
    }
    computed["outputs"] = {
        "recovered_utterances.jsonl": {
            "identity": list(journal_identity),
            "sha256": hashlib.sha256(journal_raw).hexdigest(),
            "size": len(journal_raw),
        },
        "transcript_recovered.txt": {
            "identity": list(transcript_identity),
            "sha256": hashlib.sha256(transcript_raw).hexdigest(),
            "size": len(transcript_raw),
        },
    }
    _tx_write_intent(transaction_descriptor, computed, replace=True)
    if _tx_read_intent(transaction_descriptor) != computed:
        raise VadRecoveryPublicationCorrupt(
            "VAD recovery computed intent did not persist"
        )
    return computed


def _tx_revalidate_source_authority(
    session_descriptor: int, intent: dict, *, expected_status: str
) -> None:
    state_current = _tx_read_regular_bytes_at(
        session_descriptor,
        "session.json",
        maximum_bytes=_VAD_STATE_MAX_BYTES,
        required=True,
    )
    assert state_current is not None
    state_raw, _state_identity, _state_digest = state_current
    state_value = _tx_state(state_raw, intent["session_id"], expected_status)
    if _tx_state_authority(state_value) != intent["state_authority"]:
        raise VadRecoverySourceChanged("VAD recovery session authority changed")
    for name, item in intent["sources"].items():
        if name == "session.json" or name in _VAD_OUTPUT_NAMES:
            continue
        expected = item["authority_identity"]
        current = _tx_stat_identity_at(session_descriptor, name)
        if current != (tuple(expected) if expected is not None else None):
            raise VadRecoverySourceChanged(f"VAD recovery source changed: {name}")


def _tx_output_matches(
    directory_descriptor: int, name: str, output: dict
) -> bool:
    try:
        digest, size, identity = _tx_digest_at(
            directory_descriptor, name, maximum_bytes=_MAX_OUTPUT_BYTES
        )
    except VadRecoveryError:
        return False
    return (
        identity == tuple(output["identity"])
        and digest == output["sha256"]
        and size == output["size"]
    )


def _tx_publish_generation(session: Path, intent: dict) -> None:
    if intent["phase"] != "computed":
        raise VadRecoveryPublicationCorrupt("VAD recovery generation is not computed")
    import session_lifecycle

    with session_lifecycle.artifact_producer(session.name):
        session_path, session_descriptor, _identity = _open_session_directory(
            str(session)
        )
        try:
            owner = _tx_directory_identity(os.fstat(session_descriptor))
            if owner != tuple(intent["directory_identity"]):
                raise VadRecoverySourceChanged(
                    "VAD recovery session directory changed"
                )
            transaction_descriptor, transaction_identity = (
                _tx_open_private_directory_at(
                    session_descriptor,
                    VAD_TRANSACTION_DIR,
                    "VAD recovery transaction directory",
                )
            )
            try:
                if transaction_identity != tuple(intent["transaction_identity"]):
                    raise VadRecoveryPublicationCorrupt(
                        "VAD recovery transaction directory changed"
                    )
                if _tx_read_intent(transaction_descriptor) != intent:
                    raise VadRecoveryPublicationCorrupt(
                        "VAD recovery generation intent changed"
                    )
                _tx_revalidate_source_authority(
                    session_descriptor, intent, expected_status="deferred"
                )
                states: dict[str, str] = {}
                for name in _VAD_OUTPUT_NAMES:
                    canonical = _tx_stat_publication_at(session_descriptor, name)
                    staged = _tx_stat_publication_at(transaction_descriptor, name)
                    expected = tuple(intent["outputs"][name]["identity"])
                    original_value = intent["originals"][name]
                    if (
                        canonical == expected
                        and staged is None
                        and _tx_output_matches(
                            session_descriptor, name, intent["outputs"][name]
                        )
                    ):
                        states[name] = "published"
                    elif (
                        _tx_original_matches(
                            session_descriptor, name, original_value
                        )
                        and staged == expected
                        and _tx_output_matches(
                            transaction_descriptor, name, intent["outputs"][name]
                        )
                    ):
                        states[name] = "staged"
                    else:
                        raise VadRecoveryPublicationCorrupt(
                            f"VAD recovery output generation conflicts: {name}"
                        )
                for name in _VAD_OUTPUT_NAMES:
                    if states[name] != "staged":
                        continue
                    expected = tuple(intent["outputs"][name]["identity"])
                    if _tx_stat_publication_at(transaction_descriptor, name) != expected:
                        raise VadRecoveryPublicationCorrupt(
                            f"VAD recovery staged output changed: {name}"
                        )
                    os.replace(
                        name,
                        name,
                        src_dir_fd=transaction_descriptor,
                        dst_dir_fd=session_descriptor,
                    )
                    os.fsync(session_descriptor)
                    # The destination must be the exact staged inode. Merely
                    # matching size/mode permits a same-sized post-rename swap.
                    if (
                        _tx_stat_publication_at(session_descriptor, name) != expected
                        or _tx_stat_publication_at(transaction_descriptor, name)
                        is not None
                        or not _tx_output_matches(
                            session_descriptor, name, intent["outputs"][name]
                        )
                    ):
                        raise VadRecoveryPublicationCorrupt(
                            f"VAD recovery output changed during publication: {name}"
                        )
                for name in _VAD_OUTPUT_NAMES:
                    expected = tuple(intent["outputs"][name]["identity"])
                    if (
                        _tx_stat_publication_at(session_descriptor, name) != expected
                        or _tx_stat_publication_at(transaction_descriptor, name)
                        is not None
                        or not _tx_output_matches(
                            session_descriptor, name, intent["outputs"][name]
                        )
                    ):
                        raise VadRecoveryPublicationCorrupt(
                            f"VAD recovery publication is incomplete: {name}"
                        )
                _verify_session_directory(
                    session_path,
                    session_descriptor,
                    (owner[0], owner[1]),
                )
            finally:
                os.close(transaction_descriptor)
        finally:
            os.close(session_descriptor)


def vad_generation_prepared(session: Path) -> bool:
    try:
        session_path, session_descriptor, identity = _open_session_directory(str(session))
        try:
            transaction_descriptor, transaction_identity = (
                _tx_open_private_directory_at(
                    session_descriptor,
                    VAD_TRANSACTION_DIR,
                    "VAD recovery transaction directory",
                )
            )
            try:
                intent = _tx_read_intent(transaction_descriptor)
                return (
                    intent["session_id"] == session.name
                    and tuple(intent["directory_identity"])
                    == _tx_directory_identity(os.fstat(session_descriptor))
                    and tuple(intent["transaction_identity"])
                    == transaction_identity
                )
            finally:
                os.close(transaction_descriptor)
        finally:
            _verify_session_directory(session_path, session_descriptor, identity)
            os.close(session_descriptor)
    except Exception:
        return False


def cleanup_completed_vad_publication(session: Path) -> bool:
    """Remove intent only after the parent has durably marked the job complete."""
    try:
        session_path, session_descriptor, identity = _open_session_directory(str(session))
    except VadRecoveryError:
        return False
    try:
        try:
            transaction_descriptor, transaction_identity = (
                _tx_open_private_directory_at(
                    session_descriptor,
                    VAD_TRANSACTION_DIR,
                    "VAD recovery transaction directory",
                )
            )
        except VadRecoveryPublicationCorrupt:
            return False
        try:
            intent = _tx_read_intent(transaction_descriptor)
            if intent["phase"] != "computed":
                return False
            state_current = _tx_read_regular_bytes_at(
                session_descriptor,
                "session.json",
                maximum_bytes=_VAD_STATE_MAX_BYTES,
                required=True,
            )
            assert state_current is not None
            _tx_state(state_current[0], session.name, "complete")
            if (
                tuple(intent["directory_identity"])
                != _tx_directory_identity(os.fstat(session_descriptor))
                or tuple(intent["transaction_identity"]) != transaction_identity
            ):
                return False
            for name in _VAD_OUTPUT_NAMES:
                if (
                    _tx_stat_publication_at(session_descriptor, name)
                    != tuple(intent["outputs"][name]["identity"])
                    or _tx_stat_publication_at(transaction_descriptor, name) is not None
                    or not _tx_output_matches(
                        session_descriptor, name, intent["outputs"][name]
                    )
                ):
                    return False
        except (VadRecoveryError, OSError, ValueError, TypeError):
            return False
        finally:
            os.close(transaction_descriptor)
        removed = _tx_remove_transaction_at(
            session_descriptor,
            VAD_TRANSACTION_DIR,
            expected_identity=transaction_identity,
        )
        _verify_session_directory(session_path, session_descriptor, identity)
        return removed
    finally:
        os.close(session_descriptor)


def quarantine_vad_publication(session: Path) -> None:
    import session_lifecycle

    try:
        with session_lifecycle.artifact_producer(session.name):
            _session_path, session_descriptor, _identity = _open_session_directory(
                str(session)
            )
            try:
                transaction = os.stat(
                    VAD_TRANSACTION_DIR,
                    dir_fd=session_descriptor,
                    follow_symlinks=False,
                )
                if not stat.S_ISDIR(transaction.st_mode):
                    return
                try:
                    os.stat(
                        VAD_QUARANTINE_DIR,
                        dir_fd=session_descriptor,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    os.rename(
                        VAD_TRANSACTION_DIR,
                        VAD_QUARANTINE_DIR,
                        src_dir_fd=session_descriptor,
                        dst_dir_fd=session_descriptor,
                    )
                    os.fsync(session_descriptor)
            finally:
                os.close(session_descriptor)
    except (
        VadRecoveryError,
        OSError,
        session_lifecycle.SessionPurged,
        session_lifecycle.SessionWorkBusy,
    ):
        return


def run_transaction(
    session_dir: str,
    *,
    stt_engine_factory=None,
    term_engine_factory=None,
    load_audio=None,
) -> dict:
    import session_lifecycle

    session = validated_session_path(session_dir)
    with session_lifecycle.exclusive_operation(session.name, "vad_recovery"):
        try:
            transaction_descriptor, transaction_identity, intent = (
                _tx_prepare_generation(session)
            )
        except OSError as exc:
            if session_lifecycle.is_tombstoned(session.name):
                raise session_lifecycle.SessionPurged(
                    "session artifact production is fenced"
                ) from None
            raise VadRecoveryRetryable(
                "VAD recovery preparation I/O failed"
            ) from exc
        try:
            try:
                intent = _tx_compute_generation(
                    session,
                    transaction_descriptor,
                    transaction_identity,
                    intent,
                    stt_engine_factory=stt_engine_factory,
                    term_engine_factory=term_engine_factory,
                    load_audio=load_audio,
                )
            except OSError as exc:
                if session_lifecycle.is_tombstoned(session.name):
                    raise session_lifecycle.SessionPurged(
                        "session artifact production is fenced"
                    ) from None
                raise VadRecoveryRetryable(
                    "VAD recovery compute I/O failed"
                ) from exc
            except VadRecoveryError:
                if session_lifecycle.is_tombstoned(session.name):
                    raise session_lifecycle.SessionPurged(
                        "session artifact production is fenced"
                    ) from None
                raise
        finally:
            os.close(transaction_descriptor)
        try:
            _tx_publish_generation(session, intent)
        except OSError as exc:
            if session_lifecycle.is_tombstoned(session.name):
                raise session_lifecycle.SessionPurged(
                    "session artifact production is fenced"
                ) from None
            raise VadRecoveryRetryable(
                "VAD recovery publication I/O failed"
            ) from exc
        return {
            "enabled": True,
            "candidates": intent["metrics"]["candidates"],
            "recovered": intent["metrics"]["recovered"],
        }

# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------

def run(
    session_dir: str,
    *,
    env: dict | None = None,
    stt_engine_factory=None,
    term_engine_factory=None,
    load_audio=None,
) -> dict:
    """Run the durable prepare/compute/publish protocol; retain typed outcome."""
    if not vad_recovery_enabled(env):
        return {"enabled": False, "candidates": 0, "recovered": 0}
    try:
        return run_transaction(
            session_dir,
            stt_engine_factory=stt_engine_factory,
            term_engine_factory=term_engine_factory,
            load_audio=load_audio,
        )
    except VadRecoveryPublicationCorrupt as exc:
        quarantine_vad_publication(_lexical_session_path(session_dir))
        return {
            "enabled": True,
            "error": str(exc),
            "corrupt": True,
            "candidates": 0,
            "recovered": 0,
        }
    except (VadRecoveryRetryable, VadRecoverySourceChanged) as exc:
        return {
            "enabled": True,
            "error": str(exc),
            "retryable": True,
            "candidates": 0,
            "recovered": 0,
        }
    except VadRecoveryNotEligible as exc:
        return {
            "enabled": True,
            "error": str(exc),
            "not_eligible": True,
            "candidates": 0,
            "recovered": 0,
        }
    except Exception as exc:
        return {
            "enabled": True,
            "error": str(exc),
            "candidates": 0,
            "recovered": 0,
        }
