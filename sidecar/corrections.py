"""Programmatic writer for recordings/<session>/corrections.jsonl (U29).

Until now corrections.jsonl was hand-authored JSON — the measured bottleneck for
the whole self-improvement/training effort was correction VOLUME, and hand-editing
JSONL is a wall no non-developer will climb. This module is the small, validated
writer a UI (or WS "correction" command) calls so a one-click "fix this line"
produces a schema-correct row that training/meetings/build_pairs.py can consume.

Schema (docs/CONTRACTS.md): one JSON object per line, append-only:
  {"utt_id","error_side","corrected_asr","corrected_mt","note","ts"}
error_side is mandatory ("asr"|"mt"|"both"|"none") — it is what keeps the
derived ASR and MT training sets uncontaminated. 100% local; only touches
corrections.jsonl, never the audio or transcript.

2026-08-06 audit (E-10, "the living eval set"): "none" is the fourth value.
It reads exactly as it says — NO side was in error — and it is how the
wrap-up's verification step records a line a human read, listened to, and
confirmed as already correct. A confirmed line is at least as valuable to the
eval corpus as a corrected one (it is a verified reference pair AND evidence
the pipeline got it right), and there was previously no way to say so: the
file could only ever hold failures, so the corpus it fed could only ever
measure the tail. It carries BOTH texts, because a confirmation with nothing
confirmed is not a claim about anything. This does not weaken the older rule
that silence is never treated as "this was perfect" — an explicit "none" row
is the opposite of silence.
"""
import datetime
import json
import os

VALID_ERROR_SIDES = ("asr", "mt", "both", "none")


class CorrectionError(ValueError):
    """Raised for a malformed correction (bad error_side / missing fields)."""


def _learn_saved_correction(session_dir: str, row: dict, *, replay: bool = False) -> None:
    try:
        from correction_learning import learn_from_correction, retry_personal_translation_learning
        if replay:
            retry_personal_translation_learning(session_dir, row)
        else:
            learn_from_correction(session_dir, row)
    except Exception as error:
        # ACK covers the durable primary row. Purge separately refuses to
        # remove it until its personal translation copy is established.
        print(f"[corrections] personal learning pending: {error}", flush=True)


def build_correction(
    utt_id: str,
    error_side: str,
    corrected_asr: str | None = None,
    corrected_mt: str | None = None,
    note: str = "",
) -> dict:
    """Validate + assemble one correction row. Raises CorrectionError if the row
    would be unusable by the training join."""
    if not utt_id:
        raise CorrectionError("utt_id is required")
    if error_side not in VALID_ERROR_SIDES:
        raise CorrectionError(f"error_side must be one of {VALID_ERROR_SIDES}, got {error_side!r}")
    # The side(s) named as wrong must actually carry a correction, else the row
    # is signal-free and would silently produce no training pair.
    if error_side in ("asr", "both") and not (corrected_asr and corrected_asr.strip()):
        raise CorrectionError("error_side includes 'asr' but corrected_asr is empty")
    if error_side in ("mt", "both") and not (corrected_mt and corrected_mt.strip()):
        raise CorrectionError("error_side includes 'mt' but corrected_mt is empty")
    # E-10: "none" claims both sides are already right, so both have to be
    # recorded. A confirmation that names no text is unverifiable after the
    # fact — the manifest can be relabeled, rewritten by the diarization pass,
    # or purged, and then nobody can tell what was actually confirmed.
    if error_side == "none" and not (
            (corrected_asr and corrected_asr.strip())
            and (corrected_mt and corrected_mt.strip())):
        raise CorrectionError(
            "error_side 'none' confirms both sides, so both corrected_asr and "
            "corrected_mt must carry the confirmed text")
    return {
        "utt_id": utt_id,
        "error_side": error_side,
        "corrected_asr": corrected_asr.strip() if corrected_asr else None,
        "corrected_mt": corrected_mt.strip() if corrected_mt else None,
        "note": note or "",
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="microseconds"),
    }


def append_correction(
    session_dir: str,
    utt_id: str,
    error_side: str,
    corrected_asr: str | None = None,
    corrected_mt: str | None = None,
    note: str = "",
    request_id: str | None = None,
) -> dict:
    """Validate + append one correction row to the session's corrections.jsonl.
    Returns the written row. Raises CorrectionError on bad input or FileNotFound
    if the session dir doesn't exist (never creates a stray session folder)."""
    if not os.path.isdir(session_dir):
        raise FileNotFoundError(f"session dir not found: {session_dir}")
    row = build_correction(utt_id, error_side, corrected_asr, corrected_mt, note)
    if request_id is not None:
        if not isinstance(request_id, str) or not request_id.strip():
            raise CorrectionError("request_id must be a non-empty string")
        row["request_id"] = request_id
    path = os.path.join(session_dir, "corrections.jsonl")
    # A receipt can be lost after fsync (for example during a reconnect). A
    # retry with the same identity must replay the durable result, never append
    # the human verdict twice. Reject identity reuse with different content.
    if request_id is not None and os.path.exists(path):
        latest_for_utterance = None
        matching_request = None
        with open(path, encoding="utf-8") as existing:
            for line in existing:
                if not line.strip():
                    continue
                try:
                    prior = json.loads(line)
                except (TypeError, ValueError):
                    continue
                if not isinstance(prior, dict):
                    continue
                if prior.get("utt_id") == row["utt_id"]:
                    latest_for_utterance = prior
                if prior.get("request_id") != request_id:
                    continue
                comparable = {
                    key: prior.get(key)
                    for key in (
                        "utt_id", "error_side", "corrected_asr", "corrected_mt",
                        "note", "request_id",
                    )
                }
                expected = {key: row.get(key) for key in comparable}
                if comparable != expected:
                    raise CorrectionError("request_id was already used for another correction")
                matching_request = prior
        if matching_request is not None:
            _learn_saved_correction(session_dir, matching_request, replay=True)
            return matching_request
        if latest_for_utterance is not None:
            content_keys = (
                "utt_id", "error_side", "corrected_asr", "corrected_mt", "note",
            )
            if all(latest_for_utterance.get(key) == row.get(key) for key in content_keys):
                _learn_saved_correction(session_dir, latest_for_utterance, replay=True)
                return latest_for_utterance
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    # Learning is downstream of the durable correction and best-effort.  A
    # full/unwritable optional learning store must never tell the editor that
    # its correction was lost when corrections.jsonl already contains it.
    _learn_saved_correction(session_dir, row)
    return row
