"""Frozen source and pending-ASR ownership identity for durable MT journals."""

import hashlib
import json

import asr_lineage


# M2.002 -- the frozen identity of a deferred MT job: exactly the source text
# and direction that were admitted. Anything resumed from the journal must
# match this or it is not the job that was admitted.
def _source_digest(job: dict) -> str:
    h = hashlib.sha256()
    h.update(str(job.get("text") or "").encode("utf-8"))
    h.update(b"\x00")
    h.update(str(job.get("direction") or "").encode("utf-8"))
    if job.get("pending_final_proof_digest"):
        h.update(b"\x00")
        h.update(str(job["pending_final_proof_digest"]).encode("ascii"))
    if job.get("completion_contract"):
        h.update(b"\x00")
        h.update(str(job["completion_contract"]).encode("ascii"))
    return h.hexdigest()


_OWNER_PROOF_FIELDS = (
    "job_id",
    "session_id",
    "channel",
    "audio_start_sample",
    "audio_end_sample",
    "text_sha256",
    "audio_sha256",
    "language",
    "direction",
)

# The append-only deferred ledger freezes semantic/ownership input, not a
# mutable worker object's instrumentation. In particular `_resource_*` and
# `mt_admit_ms` are added after the first admission and must never make an
# ordinary retry look like a conflicting second job.
_DEFERRED_DURABLE_FIELDS = frozenset(
    {
        "job_id",
        "id",
        "thought_id",
        "session_id",
        "channel",
        "kind",
        "text",
        "language",
        "direction",
        "speaker",
        "speakerColor",
        "speaker_provisional",
        "audio_start",
        "audio_end",
        "cut_reason",
        "flush_reason",
        "partial_skips",
        "avg_logprob",
        "no_speech_prob",
        "draft_text_snapshot",
        "trace_ids",
        "eos_t",
        "speech_end_t",
        "gate_ms",
        "stt_done",
        "stt_ms",
        "enq_t",
        "durable_admission",
        "source_digest",
        "pending_final_job_ids",
        "pending_final_proofs",
        "pending_final_proof_digest",
        "backlog",
        "backlog_since",
        "mt_admission_order",
        "completion_contract",
        "asr_lineage",
        "asr_lineage_digest",
    }
)


def _owner_proof_manifest_digest(job: dict) -> str | None:
    """Validate and hash the ordered pending-ASR ownership transfer."""
    pending_ids = job.get("pending_final_job_ids") or []
    proofs = job.get("pending_final_proofs") or []
    if not pending_ids and not proofs:
        return None
    if (
        not isinstance(pending_ids, list)
        or not isinstance(proofs, list)
        or len(pending_ids) != len(proofs)
        or len(set(pending_ids)) != len(pending_ids)
    ):
        raise ValueError("authoritative MT owner manifest is invalid")
    job_session = job.get("session_id")
    job_channel = job.get("channel")
    job_language = job.get("language")
    job_direction = job.get("direction")
    if (
        not isinstance(job_session, str)
        or not job_session
        or job_channel not in {"mic", "system"}
        or not isinstance(job_language, str)
        or not job_language
        or not isinstance(job_direction, str)
        or not job_direction
    ):
        raise ValueError("authoritative MT owner policy is invalid")
    canonical = []
    prior_end = -1
    for pending_id, proof in zip(pending_ids, proofs):
        if not isinstance(pending_id, str) or not pending_id:
            raise ValueError("authoritative MT owner identity is invalid")
        if not isinstance(proof, dict) or proof.get("job_id") != pending_id:
            raise ValueError("authoritative MT owner manifest is inconsistent")
        item = {field: proof.get(field) for field in _OWNER_PROOF_FIELDS}
        if (
            item["session_id"] != job_session
            or item["channel"] != job_channel
            or not isinstance(item["audio_start_sample"], int)
            or isinstance(item["audio_start_sample"], bool)
            or item["audio_start_sample"] < 0
            or not isinstance(item["audio_end_sample"], int)
            or isinstance(item["audio_end_sample"], bool)
            or item["audio_end_sample"] <= item["audio_start_sample"]
            or not isinstance(item["text_sha256"], str)
            or len(item["text_sha256"]) != 64
            or any(ch not in "0123456789abcdef" for ch in item["text_sha256"])
            or not isinstance(item["audio_sha256"], str)
            or len(item["audio_sha256"]) != 64
            or any(ch not in "0123456789abcdef" for ch in item["audio_sha256"])
            or item["language"] != job_language
            or item["direction"] != job_direction
            or item["audio_start_sample"] < prior_end
        ):
            raise ValueError("authoritative MT owner proof is invalid")
        canonical.append(item)
        prior_end = item["audio_end_sample"]
    return hashlib.sha256(
        json.dumps(
            canonical,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def source_digest_matches(job: dict) -> bool:
    """Whether a journal row still carries the text/direction it froze.

    Fail-CLOSED on a row that has a digest which does not match: a mismatch
    means the row is not the job that was admitted (a torn append, a later
    revision of the same utterance, an edited journal), and translating it
    anyway would emit authoritative output the session never admitted.

    A row with NO digest is a pre-M2.002 journal entry and is accepted, so an
    in-flight upgrade does not strand a user's existing backlog.
    """
    if not asr_lineage.digest_matches(
        job.get("asr_lineage"),
        job.get("asr_lineage_digest"),
        source_text=str(job.get("text") or ""),
        direction=str(job.get("direction") or ""),
    ):
        return False
    try:
        owner_digest = _owner_proof_manifest_digest(job)
    except (TypeError, ValueError):
        return False
    if owner_digest != job.get("pending_final_proof_digest"):
        return False
    recorded = job.get("source_digest")
    if not recorded:
        return owner_digest is None and job.get("completion_contract") is None
    return str(recorded) == _source_digest(job)
