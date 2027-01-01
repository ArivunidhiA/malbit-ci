"""Privacy-safe persistence for dropped authoritative ASR finals (M-52).

The journal is diagnostic evidence, not a transcript.  Its schema has no text,
token, prompt, speaker, filename, or model-output field, and every free-form
label is reduced to a short machine-token alphabet before it can reach disk.
"""

from __future__ import annotations

import json
import math
import os
import re
import stat
import threading
import time
from pathlib import Path


JOURNAL_NAME = "asr_drops.jsonl"
MAX_JOURNAL_BYTES = 8 * 1024 * 1024
_JOURNAL_LOCK = threading.Lock()
_TOKEN_RE = re.compile(r"[^a-z0-9_.:-]+")
_CHANNELS = frozenset({"mic", "system", "combined", "unknown"})
_CUT_REASONS = frozenset({
    "cap", "cap_silence", "discontinuity", "vad_silence", "unknown",
})
_DROP_REASONS = frozenset({
    "below_min_audio",
    "decode_error",
    "degenerate",
    "empty_content",
    "empty_final",
    "hallucination",
    "prompt_echo",
    "scheduler_cancelled",
    "scheduler_deferred",
    "speech_language_uncertain",
    "speech_measurement_uncertain",
    "third_language_probability",
    "transcribe_error",
    "unsupported_script",
    "audio_gate:empty",
    "audio_gate:low_voiced_energy",
    "audio_gate:noise_like_spectrum",
    "audio_gate:rejected",
    "audio_gate:silero_no_speech",
    "audio_gate:too_short",
})
_LID_MECHANISMS = frozenset({"probabilities", "single_label", "unknown"})
_GATE_OUTCOMES = frozenset({
    "disabled",
    "evidence_insufficient",
    "evidence_invalid",
    "evidence_unavailable",
    "hangul_exempt",
    "ko_en_mass_above_threshold",
    "product_language_top",
    "third_language_quarantined",
    "unknown",
})


def _token(value: object, *, fallback: str, maximum: int = 64) -> str:
    normalized = _TOKEN_RE.sub("_", str(value or "").strip().lower()).strip("_.:-")
    return (normalized or fallback)[:maximum]


def _enum_token(
    value: object,
    allowed: frozenset[str],
    *,
    missing: str = "unknown",
) -> str:
    """Reduce categorical telemetry to an audited enum, never free-form text."""
    normalized = _token(value, fallback=missing)
    return normalized if normalized in allowed else "other"


def normalize_cut_reason(value: object) -> str:
    return _enum_token(value, _CUT_REASONS)


def normalize_drop_reason(value: object) -> str:
    return _enum_token(value, _DROP_REASONS)


def _number(
    value: object, *, minimum: float, maximum: float, decimals: int = 6
) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(min(maximum, max(minimum, number)), decimals)


def sanitize_lid_evidence(value: object) -> dict | None:
    """Return only the five fixed probability fields plus mechanism."""
    if not isinstance(value, dict):
        return None
    top = value.get("top_language")
    return {
        "mechanism": _enum_token(value.get("mechanism"), _LID_MECHANISMS),
        "top_language": (
            _token(top, fallback="unknown", maximum=24) if top else None
        ),
        "top_probability": _number(
            value.get("top_probability"), minimum=0.0, maximum=1.0
        ),
        "ko_probability": _number(
            value.get("ko_probability"), minimum=0.0, maximum=1.0
        ),
        "en_probability": _number(
            value.get("en_probability"), minimum=0.0, maximum=1.0
        ),
        "ko_en_probability_mass": _number(
            value.get("ko_en_probability_mass"), minimum=0.0, maximum=1.0
        ),
    }


def sanitize_gate(value: object) -> dict | None:
    if not isinstance(value, dict):
        return None
    return {
        "enabled": bool(value.get("enabled", False)),
        "ko_en_mass_threshold": _number(
            value.get("ko_en_mass_threshold"), minimum=0.0, maximum=1.0
        ),
        "outcome": _enum_token(value.get("outcome"), _GATE_OUTCOMES),
        "quarantined": bool(value.get("quarantined", False)),
    }


# WP-V1 (plan 03, item 61a + 0i): schema v2 bounded numeric fields. All are
# optional/None-able so callers that cannot supply them (e.g. the decode-drop
# site, which never runs the VAD ladder) still produce a valid, honest row --
# a missing field reads as null, never as a fabricated zero.
_SECONDS_BOUND = 86_400.0  # 24h; matches utterance_ms's ms-domain bound


def build_drop_record(
    *,
    channel: object,
    cut_reason: object,
    drop_reason: object,
    utterance_ms: object,
    avg_logprob: object = None,
    no_speech_prob: object = None,
    lid_evidence: object = None,
    third_language_gate: object = None,
    recorded_unix_ms: int | None = None,
    audio_start_s: object = None,
    audio_end_s: object = None,
    silero_speech_sec: object = None,
    vad_speech_sec_t015: object = None,
    vad_speech_sec_t005: object = None,
    vad_threshold: object = None,
    dbfs: object = None,
    zero_ratio: object = None,
    peak: object = None,
) -> dict:
    """Build the complete, bounded journal schema (v2) from named non-content
    inputs. v2 adds audio-timeline offsets (the 0i fix) and VAD rejection
    evidence (WP-V1) on top of the v1 fields, which are unchanged; readers
    must tolerate both a v1 row (no v2 keys) and a v2 row (v2 keys present,
    individually nullable) since historical journals stay on disk."""
    return {
        "schema_version": 2,
        "recorded_unix_ms": int(
            recorded_unix_ms if recorded_unix_ms is not None else time.time() * 1000
        ),
        "channel": _enum_token(channel, _CHANNELS),
        "cut_reason": normalize_cut_reason(cut_reason),
        "drop_reason": normalize_drop_reason(drop_reason),
        "utterance_ms": _number(utterance_ms, minimum=0.0, maximum=86_400_000.0),
        "avg_logprob": _number(avg_logprob, minimum=-100.0, maximum=0.0),
        "no_speech_prob": _number(no_speech_prob, minimum=0.0, maximum=1.0),
        "lid_evidence": sanitize_lid_evidence(lid_evidence),
        "third_language_gate": sanitize_gate(third_language_gate),
        # -- v2: seconds on the channel's audio timeline (sample offset /
        # 16000), directly locatable in mic.pcm/audio.wav -- the 0i fix for
        # recorded_unix_ms's 11.8s residual std (that field is log time, not
        # audio time, and stays for compatibility).
        "audio_start_s": _number(
            audio_start_s, minimum=0.0, maximum=_SECONDS_BOUND, decimals=3
        ),
        "audio_end_s": _number(
            audio_end_s, minimum=0.0, maximum=_SECONDS_BOUND, decimals=3
        ),
        # -- v2: the production gate's own credited seconds at the live
        # threshold (already computed by the caller; previously discarded).
        "silero_speech_sec": _number(
            silero_speech_sec, minimum=0.0, maximum=_SECONDS_BOUND
        ),
        # -- v2: threshold-ladder near-miss evidence (0.15 / 0.05), gate-path
        # rejections only -- see vad_silero.rejection_evidence().
        "vad_speech_sec_t015": _number(
            vad_speech_sec_t015, minimum=0.0, maximum=_SECONDS_BOUND
        ),
        "vad_speech_sec_t005": _number(
            vad_speech_sec_t005, minimum=0.0, maximum=_SECONDS_BOUND
        ),
        # -- v2: the LIVE production threshold at journal time, so a future
        # retune stays interpretable against old journals.
        "vad_threshold": _number(vad_threshold, minimum=0.0, maximum=1.0),
        # -- v2: dBFS / zero-ratio / peak, gate-path rejections only. zero_ratio
        # is item 0's capture-hole fingerprint -- it is what lets a reader tell
        # "the gate correctly rejected a digital-silence hole" (plan 01's
        # fault) from "the gate wrongly rejected real speech" using this row
        # alone, without re-opening the audio file.
        "dbfs": _number(dbfs, minimum=-120.0, maximum=0.0),
        "zero_ratio": _number(zero_ratio, minimum=0.0, maximum=1.0),
        "peak": _number(peak, minimum=0.0, maximum=1.0),
    }


def append_drop_record(directory: str | os.PathLike | None, record: dict) -> bool:
    """Append one atomic JSONL record with 0600 permissions; never raises."""
    if not directory:
        return False
    try:
        root = Path(directory)
        if root.is_symlink() or not root.is_dir():
            return False
        path = root / JOURNAL_NAME
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        payload = (
            json.dumps(record, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode("ascii")
        # Fixed schema + bounded tokens keeps one append comfortably atomic.
        if len(payload) > 4096:
            return False
        # Both capture channels can resolve a final concurrently. The in-process
        # lock makes the size ceiling strict rather than permitting two writers
        # to race past it between fstat and append.
        with _JOURNAL_LOCK:
            descriptor = os.open(path, flags, 0o600)
            try:
                info = os.fstat(descriptor)
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_size + len(payload) > MAX_JOURNAL_BYTES
                ):
                    return False
                # Also repair a pre-existing journal created with broader bits.
                # fchmod is Unix-only; Windows ACLs are owned by the private
                # session directory and Python may not expose this function.
                fchmod = getattr(os, "fchmod", None)
                if callable(fchmod):
                    fchmod(descriptor, 0o600)
                os.write(descriptor, payload)
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        return True
    except (OSError, TypeError, ValueError):
        return False


def note_final(
    metrics,
    *,
    directory: str | os.PathLike | None,
    log_metric=None,
    channel: object,
    cut_reason: object,
    drop_reason: object | None,
    utterance_ms: object,
    avg_logprob: object = None,
    no_speech_prob: object = None,
    lid_evidence: object = None,
    third_language_gate: object = None,
    audio_start_s: object = None,
    audio_end_s: object = None,
    silero_speech_sec: object = None,
    vad_speech_sec_t015: object = None,
    vad_speech_sec_t005: object = None,
    vad_threshold: object = None,
    dbfs: object = None,
    zero_ratio: object = None,
    peak: object = None,
    loop_collapsed: object = None,
) -> dict:
    """Update aggregate counters and, for drops, append a content-free row.

    The v2 evidence kwargs (WP-V1) are optional on every caller: the
    decode-drop site has audio_start_s/audio_end_s but not the VAD-ladder/
    dBFS fields (gate-path only, evidence computed before decode even runs),
    and non-drop finals only ever reach the always-logged telemetry line
    below, never the journal. `loop_collapsed` (WP-V4) is telemetry-only by
    design -- a collapsed-and-kept final is never a drop, so it is never
    written into build_drop_record's schema at all.
    """
    normalized_cut = normalize_cut_reason(cut_reason)
    normalized_drop = (
        normalize_drop_reason(drop_reason)
        if drop_reason else None
    )
    metrics.record_asr_final(normalized_cut, drop_reason=normalized_drop)
    summary = metrics.asr_diagnostic_summary()
    if callable(log_metric):
        try:
            # Unlike the drop journal, metrics.log receives every final. This
            # is the evidence surface needed to calibrate (not guess) a future
            # third-language threshold, while still exposing only the same
            # fixed, content-free fields.
            final_telemetry = {
                "schema_version": 2,
                "recorded_unix_ms": int(time.time() * 1000),
                "channel": _enum_token(channel, _CHANNELS),
                "cut_reason": normalized_cut,
                "dropped": normalized_drop is not None,
                "drop_reason": normalized_drop,
                "utterance_ms": _number(
                    utterance_ms, minimum=0.0, maximum=86_400_000.0
                ),
                "avg_logprob": _number(
                    avg_logprob, minimum=-100.0, maximum=0.0
                ),
                "no_speech_prob": _number(
                    no_speech_prob, minimum=0.0, maximum=1.0
                ),
                "lid_evidence": sanitize_lid_evidence(lid_evidence),
                "third_language_gate": sanitize_gate(third_language_gate),
                "audio_start_s": _number(
                    audio_start_s, minimum=0.0, maximum=_SECONDS_BOUND, decimals=3
                ),
                "audio_end_s": _number(
                    audio_end_s, minimum=0.0, maximum=_SECONDS_BOUND, decimals=3
                ),
                "silero_speech_sec": _number(
                    silero_speech_sec, minimum=0.0, maximum=_SECONDS_BOUND
                ),
                "vad_speech_sec_t015": _number(
                    vad_speech_sec_t015, minimum=0.0, maximum=_SECONDS_BOUND
                ),
                "vad_speech_sec_t005": _number(
                    vad_speech_sec_t005, minimum=0.0, maximum=_SECONDS_BOUND
                ),
                "vad_threshold": _number(vad_threshold, minimum=0.0, maximum=1.0),
                "dbfs": _number(dbfs, minimum=-120.0, maximum=0.0),
                "zero_ratio": _number(zero_ratio, minimum=0.0, maximum=1.0),
                "peak": _number(peak, minimum=0.0, maximum=1.0),
                # WP-V4: measures the loop-collapse salvage rate -- how often
                # a final that WOULD have been dropped/degenerate now survives
                # collapsed instead. Always a plain bool, never null, since
                # every final either did or did not go through the collapse.
                "loop_collapsed": bool(loop_collapsed),
            }
            log_metric("[asr-metrics] " + json.dumps(
                {**final_telemetry, **summary},
                sort_keys=True,
                separators=(",", ":"),
            ))
        except Exception:
            pass
    if normalized_drop:
        append_drop_record(directory, build_drop_record(
            channel=channel,
            cut_reason=normalized_cut,
            drop_reason=normalized_drop,
            utterance_ms=utterance_ms,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech_prob,
            lid_evidence=lid_evidence,
            third_language_gate=third_language_gate,
            audio_start_s=audio_start_s,
            audio_end_s=audio_end_s,
            silero_speech_sec=silero_speech_sec,
            vad_speech_sec_t015=vad_speech_sec_t015,
            vad_speech_sec_t005=vad_speech_sec_t005,
            vad_threshold=vad_threshold,
            dbfs=dbfs,
            zero_ratio=zero_ratio,
            peak=peak,
        ))
    return summary
