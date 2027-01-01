"""Internal provenance for authoritative ASR text.

The live transcript intentionally exposes only the accepted, normalized source
text.  This module keeps the model's exact decoder string and every accepted
fragment boundary in the durable internal journals so accuracy audits can tell
model errors from deterministic post-processing.  Historical rows without a
lineage object remain valid; a present lineage is always validated fail-closed.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Iterable


VERSION = 1
MAX_FRAGMENTS = 256
MAX_TEXT_CHARS = 65_536
MAX_LINEAGE_CHARS = 262_144
MAX_ID_CHARS = 256
_DIRECTIONS = frozenset({"ko-en", "en-ko", "zh-en", "zh-ko"})
_DECISION = re.compile(r"^[a-z0-9_]{1,96}$")
_FRAGMENT_FIELDS = frozenset({
    "pending_final_job_id",
    "fragment_id",
    "decoder_text",
    "accepted_text",
    "decision",
})
_LINEAGE_FIELDS = frozenset({"version", "fragments", "asr_text", "direction"})


class ASRLineageError(ValueError):
    """Raised when a present lineage object is incomplete or inconsistent."""


def fragment(
    *,
    pending_final_job_id: str | None,
    fragment_id: str | int,
    decoder_text: str,
    accepted_text: str,
    decision: str,
) -> dict:
    """Build and validate one immutable decoder-to-accepted fragment atom."""
    canonical_fragment_id = _identifier(
        fragment_id, "ASR lineage fragment id"
    )
    item = {
        "pending_final_job_id": pending_final_job_id,
        "fragment_id": canonical_fragment_id,
        "decoder_text": decoder_text,
        "accepted_text": accepted_text,
        "decision": decision,
    }
    _validate_fragment(item)
    return item


def build(*, fragments: Iterable[dict], asr_text: str, direction: str) -> dict:
    """Build a versioned lineage for the exact joined source handed to MT."""
    value = {
        "version": VERSION,
        "fragments": [dict(item) for item in fragments],
        "asr_text": asr_text,
        "direction": direction,
    }
    validate(value, source_text=asr_text, direction=direction)
    return value


def validate(
    value: object,
    *,
    source_text: str | None = None,
    direction: str | None = None,
) -> dict:
    """Return a defensive copy of a valid lineage or raise ``ASRLineageError``."""
    if not isinstance(value, dict) or set(value) != _LINEAGE_FIELDS:
        raise ASRLineageError("ASR lineage object is invalid")
    if value.get("version") != VERSION:
        raise ASRLineageError("ASR lineage version is unsupported")
    fragments = value.get("fragments")
    if (
        not isinstance(fragments, list)
        or not fragments
        or len(fragments) > MAX_FRAGMENTS
    ):
        raise ASRLineageError("ASR lineage fragments are invalid")
    canonical_fragments = []
    seen_pending_ids: set[str] = set()
    lineage_chars = 0
    for item in fragments:
        canonical = _validate_fragment(item)
        pending_id = canonical["pending_final_job_id"]
        if pending_id is not None:
            if pending_id in seen_pending_ids:
                raise ASRLineageError("ASR lineage repeats a pending owner")
            seen_pending_ids.add(pending_id)
        lineage_chars += len(canonical["decoder_text"])
        lineage_chars += len(canonical["accepted_text"])
        if lineage_chars > MAX_LINEAGE_CHARS:
            raise ASRLineageError("ASR lineage text exceeds its aggregate bound")
        canonical_fragments.append(canonical)
    asr_text = _text(value.get("asr_text"), "ASR lineage source", allow_empty=False)
    lineage_direction = _text(
        value.get("direction"), "ASR lineage direction", allow_empty=False
    )
    if lineage_direction not in _DIRECTIONS:
        raise ASRLineageError("ASR lineage direction is invalid")
    if source_text is not None and asr_text != source_text:
        raise ASRLineageError("ASR lineage source does not match the admitted source")
    if direction is not None and lineage_direction != direction:
        raise ASRLineageError("ASR lineage direction does not match the admitted direction")
    return {
        "version": VERSION,
        "fragments": canonical_fragments,
        "asr_text": asr_text,
        "direction": lineage_direction,
    }


def digest(value: object, *, source_text: str, direction: str) -> str:
    """Hash the canonical semantic lineage, independent of dict key order."""
    canonical = validate(value, source_text=source_text, direction=direction)
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def digest_matches(
    value: object,
    recorded_digest: object,
    *,
    source_text: str,
    direction: str,
) -> bool:
    """Accept historical absence; validate every present lineage fail-closed."""
    if value is None and recorded_digest is None:
        return True
    if value is None or not isinstance(recorded_digest, str):
        return False
    try:
        return digest(value, source_text=source_text, direction=direction) == recorded_digest
    except (ASRLineageError, UnicodeEncodeError):
        return False


def _validate_fragment(value: object) -> dict:
    if not isinstance(value, dict) or set(value) != _FRAGMENT_FIELDS:
        raise ASRLineageError("ASR lineage fragment is invalid")
    pending_id = value.get("pending_final_job_id")
    if pending_id is not None:
        pending_id = _identifier(pending_id, "ASR lineage pending owner")
    fragment_id = _identifier(
        value.get("fragment_id"), "ASR lineage fragment id"
    )
    decoder_text = _text(
        value.get("decoder_text"), "ASR lineage decoder text", allow_empty=True
    )
    accepted_text = _text(
        value.get("accepted_text"), "ASR lineage accepted text", allow_empty=False
    )
    decision = _text(value.get("decision"), "ASR lineage decision", allow_empty=False)
    if not _DECISION.fullmatch(decision):
        raise ASRLineageError("ASR lineage decision is invalid")
    return {
        "pending_final_job_id": pending_id,
        "fragment_id": fragment_id,
        "decoder_text": decoder_text,
        "accepted_text": accepted_text,
        "decision": decision,
    }


def _text(value: object, label: str, *, allow_empty: bool) -> str:
    if not isinstance(value, str) or len(value) > MAX_TEXT_CHARS:
        raise ASRLineageError(f"{label} is invalid")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ASRLineageError(f"{label} is not valid UTF-8 text") from exc
    if not allow_empty and not value:
        raise ASRLineageError(f"{label} is empty")
    return value


def _identifier(value: object, label: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ASRLineageError(f"{label} is invalid")
    canonical = str(value)
    if (
        not canonical
        or canonical != canonical.strip()
        or len(canonical) > MAX_ID_CHARS
    ):
        raise ASRLineageError(f"{label} is invalid")
    try:
        canonical.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ASRLineageError(f"{label} is not valid UTF-8 text") from exc
    return canonical
