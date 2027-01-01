"""Which ten lines of this meeting are worth a human's attention (E-10).

2026-08-06 audit (E-10, "the living eval set"): every piece of the labeling
loop already existed and none of them were connected. The pipeline computes a
per-utterance draft-vs-final divergence, the HUD has a correction editor, the
sidecar has a validated corrections.jsonl writer, and eval/import_corrections.py
joins corrections back into the eval corpus -- but nothing ever chose WHICH
lines to put in front of the owner, so in practice nobody labeled anything and
the corpus stayed at 18 quarantined rows. This module is that missing chooser.

The product claim it serves: nobody else has a labeled KO-EN
manufacturing-meeting corpus. Two or three meetings a week, ten verified lines
each, gets to the 500-1,000 row target in a quarter -- but only if the ten
lines are worth verifying and the owner is never asked to verify the same
failure twice.

Sampling, and why it is not just "top ten by divergence":

  Tier A ("diverged"): the draft caption and the authoritative final disagreed.
    That is the honest per-utterance "the ASR was unsure here" signal, and it
    is the reason E-10 names divergence. It gets the largest share.
  Tier B ("low_confidence"): the final itself is suspect for a reason
    divergence cannot see -- the MT came back untranslated, or Whisper's own
    avg_logprob/no_speech_prob say it was guessing. A meeting where the draft
    tier is switched off has NO divergence at all, and this tier is the only
    thing keeping the sampler useful there.
  Tier C ("random"): a plain random tail. Tiers A and B both select for
    trouble, and a corpus made only of trouble measures the tail, not the
    product -- the confirmed-correct lines are what tell you the baseline is
    real. Deterministically seeded, so the same meeting always yields the same
    ten and a re-open of the wrap-up is not a reroll.

Two further guards, both aimed at the exact defects
eval/validate_real_eval_candidates.py exists to catch:
  - near-duplicate `asr_text` is collapsed to its worst representative, so a
    repeated phrase ("네, 알겠습니다") cannot occupy half the batch and
    reproduce the duplicate-(src, ref) defect that quarantined the first set;
  - within tier A, picks are spread in time when possible, so one bad
    thirty-second stretch (a phone on speaker, a passing forklift) does not
    become the entire sample.

Pure and file-free apart from `build_batch`, which is the only function that
touches disk -- and it only ever READS. Nothing in this module writes anything,
least of all audio.
"""
import json
import os
import random

from stt import _char_similarity

# Ten is E-10's number and it is a UX number, not a statistical one: it is
# about what someone leaving a meeting will actually do before they close the
# laptop. The batch is skippable at every step, so this is a ceiling.
DEFAULT_LIMIT = 10

# Share of the batch each tier gets when it has enough material. Unused quota
# cascades (see `_quotas`) rather than shrinking the batch.
TIER_SHARE = (("diverged", 0.6), ("low_confidence", 0.2), ("random", 0.2))

# Whisper's own confidence, from stt.py's decode result (present on every row
# since 2026-07-25). These thresholds are deliberately loose: tier B is a
# "worth a look" tier, not a claim that the line is wrong.
LOW_LOGPROB = -0.55
HIGH_NO_SPEECH = 0.4

# Tier A only: seconds of meeting time to keep between picks while there is
# still material to choose from. One bad stretch of audio produces a run of
# consecutive high-divergence utterances, and ten samples from that run teach
# the corpus one thing.
MIN_TIME_GAP_SEC = 20.0


def draft_final_divergence(draft: str | None, final: str | None) -> float | None:
    """How far the on-screen draft caption drifted from the authoritative
    final, 0.0 (identical) .. 1.0 (nothing in common).

    Byte-for-byte the formula main.py already broadcasts on the `metrics`
    message (`round(1.0 - _char_similarity(draft_snapshot, text), 4)`), lifted
    here so the value that gets PERSISTED and the value the HUD displays can
    never drift apart. None when no draft preceded this utterance -- the draft
    tier being off is not a divergence of zero, and scoring it as one would
    quietly promote every utterance of a draft-less meeting into tier A.
    """
    if not draft:
        return None
    return round(1.0 - _char_similarity(draft, final or ""), 4)


def _normalize(text: str) -> str:
    """Same normalization eval/validate_real_eval_candidates.py uses for its
    duplicate check -- the dedupe here is only useful if it collapses exactly
    what the pre-merge gate would later reject."""
    return " ".join(str(text or "").split()).strip().lower()


def _read_jsonl(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    rows = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    except OSError:
        return []
    return rows


def already_reviewed(corrections: list[dict]) -> set[str]:
    """Utterance ids this session has already had a human verdict on --
    corrected OR confirmed. Never offered again: re-asking about a line the
    owner already ruled on is the fastest way to teach them to dismiss the
    whole step."""
    return {str(c.get("utt_id")) for c in corrections if c.get("utt_id")}


def eligible_rows(rows: list[dict], already: set[str]) -> list[dict]:
    """Rows that could become a usable eval pair if a human said "yes, this is
    right".

    Both sides are required. A confirmation asserts a (source, reference) pair,
    so a row missing either half cannot produce one -- and offering it would
    spend one of the ten slots on something that can only ever come back
    `needs_human`.
    """
    out = []
    for row in rows:
        if not row.get("id") or str(row["id"]) in already:
            continue
        if not str(row.get("asr_text") or "").strip():
            continue
        if not str(row.get("mt_text") or "").strip():
            continue
        out.append(row)
    return out


def _divergence(row: dict) -> float | None:
    value = row.get("draft_final_divergence")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _suspicion(row: dict) -> float:
    """Tier B's ordering key: bigger means "more worth a look". Additive rather
    than a priority chain because these signals are independent -- a line that
    is BOTH untranslated and low-confidence should outrank one that is only
    untranslated."""
    score = 0.0
    if row.get("mt_untranslated"):
        score += 1.0
    logprob = row.get("stt_avg_logprob")
    if isinstance(logprob, (int, float)) and not isinstance(logprob, bool):
        if logprob < LOW_LOGPROB:
            score += min(1.0, (LOW_LOGPROB - float(logprob)) / abs(LOW_LOGPROB))
    no_speech = row.get("stt_no_speech_prob")
    if isinstance(no_speech, (int, float)) and not isinstance(no_speech, bool):
        if no_speech > HIGH_NO_SPEECH:
            score += min(1.0, float(no_speech) - HIGH_NO_SPEECH)
    return round(score, 4)


def _start(row: dict) -> float:
    value = row.get("audio_start")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value)


def _dedupe(rows: list[dict]) -> list[dict]:
    """Collapse rows whose source text is identical once normalized, keeping
    the one most worth reviewing (highest divergence, then highest suspicion).

    This is the guard against reproducing the defect that quarantined the first
    real-audio set: 18 rows that were really 6 distinct (src, ref) pairs.
    Meetings are full of repeated short acknowledgements, and divergence
    ranking is happy to pick all of them.
    """
    best: dict[str, dict] = {}
    for row in rows:
        key = _normalize(row.get("asr_text"))
        current = best.get(key)
        if current is None:
            best[key] = row
            continue
        rank_new = (_divergence(row) or 0.0, _suspicion(row))
        rank_old = (_divergence(current) or 0.0, _suspicion(current))
        if rank_new > rank_old:
            best[key] = row
    # Preserve manifest order among the survivors: `best` is insertion-ordered
    # by first appearance, which is chronological because the manifest is
    # append-only.
    return list(best.values())


def _quotas(limit: int) -> dict[str, int]:
    """Split `limit` across the tiers by largest remainder.

    Flooring three shares and handing the whole remainder to one tier would
    distort small batches badly -- at limit=4 that gave tier A all four slots
    and left no room for the random tail the mix exists for. Ties go to the
    earlier tier, which is the order E-10 puts them in.
    """
    exact = [(order, name, limit * share)
             for order, (name, share) in enumerate(TIER_SHARE)]
    quotas = {name: int(value) for _, name, value in exact}
    remainder = limit - sum(quotas.values())
    by_remainder = sorted(exact, key=lambda item: (-(item[2] % 1), item[0]))
    for _, name, _value in by_remainder[:remainder]:
        quotas[name] += 1
    return quotas


def _take_spread(candidates: list[dict], count: int, min_gap: float) -> list[dict]:
    """Take `count` rows in the order given, skipping any that sit within
    `min_gap` seconds of an already-taken one; if that leaves the quota short,
    fill the remainder from the skipped rows in their original order.

    Spread is a preference, never a reason to hand back a smaller batch.
    """
    if count <= 0:
        return []
    taken: list[dict] = []
    skipped: list[dict] = []
    for row in candidates:
        if len(taken) >= count:
            skipped.append(row)
            continue
        start = _start(row)
        if any(abs(start - _start(other)) < min_gap for other in taken):
            skipped.append(row)
            continue
        taken.append(row)
    for row in skipped:
        if len(taken) >= count:
            break
        taken.append(row)
    return taken


def sample_segments(
    rows: list[dict],
    already: set[str] | None = None,
    *,
    limit: int = DEFAULT_LIMIT,
    seed: str = "",
) -> list[dict]:
    """Choose up to `limit` utterances for human verification.

    Pure: `rows` are already-parsed utterances.jsonl records, `already` is the
    set of utterance ids with an existing verdict. Deterministic for a given
    (rows, already, limit, seed) -- re-opening the wrap-up must show the same
    ten lines, not reroll them.

    Returns segments in CHRONOLOGICAL order with a `verify_reason` naming the
    tier that selected them. Chronological because the owner just sat through
    the meeting: front-to-back is the order their memory is in, and jumping
    around by score is what makes a review flow feel arbitrary.
    """
    limit = max(0, int(limit))
    if limit == 0:
        return []
    pool = _dedupe(eligible_rows(rows, already or set()))
    if not pool:
        return []

    quotas = _quotas(limit)
    chosen: list[dict] = []
    chosen_ids: set[str] = set()

    def _remaining(predicate=None) -> list[dict]:
        return [
            row for row in pool
            if str(row["id"]) not in chosen_ids and (predicate is None or predicate(row))
        ]

    def _admit(rows_in: list[dict], reason: str, count: int) -> int:
        added = 0
        for row in rows_in:
            if added >= count:
                break
            row_id = str(row["id"])
            if row_id in chosen_ids:
                continue
            picked = dict(row)
            picked["verify_reason"] = reason
            chosen.append(picked)
            chosen_ids.add(row_id)
            added += 1
        return added

    # Tier A -- diverged. `> 0` and not merely "not None": a draft that matched
    # the final exactly is evidence the ASR was STABLE there, the opposite of
    # what this tier is for.
    diverged = sorted(
        _remaining(lambda r: (_divergence(r) or 0.0) > 0.0),
        key=lambda r: (-(_divergence(r) or 0.0), _start(r), str(r["id"])),
    )
    used = _admit(
        _take_spread(diverged, quotas["diverged"], MIN_TIME_GAP_SEC),
        "diverged", quotas["diverged"],
    )
    quotas["low_confidence"] += quotas["diverged"] - used

    # Tier B -- suspect for a reason divergence cannot see.
    suspicious = sorted(
        _remaining(lambda r: _suspicion(r) > 0.0),
        key=lambda r: (-_suspicion(r), _start(r), str(r["id"])),
    )
    used = _admit(suspicious, "low_confidence", quotas["low_confidence"])
    quotas["random"] += quotas["low_confidence"] - used

    # Tier C -- the random tail. Seeded from the caller (the session id, in
    # production) so the batch is stable across re-opens and reproducible in a
    # test, without a global random state anyone else can disturb.
    tail = _remaining()
    random.Random(f"{seed}|{limit}").shuffle(tail)
    used = _admit(tail, "random", quotas["random"])

    # No top-up pass here, deliberately. An earlier revision had one "in case a
    # tier under-fills", but the cascade above already makes that impossible:
    # every unspent slot lands in `quotas["random"]`, and tier C draws from
    # ALL remaining rows, so `len(chosen)` is always exactly
    # min(limit, len(pool)). A mutation test proved the branch unreachable --
    # dead code carrying a comment that implies it matters is worse than no
    # code, so the invariant is pinned by a test instead
    # (test_the_batch_is_always_as_full_as_the_pool_allows).
    chosen.sort(key=lambda r: (_start(r), str(r["id"])))
    return chosen


def to_wire(row: dict) -> dict:
    """The subset of a manifest row the verification UI needs.

    Deliberately narrow. The manifest carries thirty-odd fields of latency and
    model instrumentation that a person confirming a translation has no use
    for, and the wrap-up is not the place to ship them to a renderer.
    """
    return {
        "utt_id": str(row.get("id")),
        "asr_text": str(row.get("asr_text") or ""),
        "mt_text": str(row.get("mt_text") or ""),
        "direction": row.get("direction"),
        "lang": row.get("lang"),
        "channel": row.get("channel") or "mic",
        "speaker": row.get("speaker"),
        "audio_filepath": row.get("audio_filepath"),
        "audio_start": _start(row),
        "audio_end": row.get("audio_end"),
        "draft_final_divergence": _divergence(row),
        "reason": row.get("verify_reason"),
    }


def build_batch(session_dir: str, limit: int = DEFAULT_LIMIT,
                seed: str | None = None) -> dict:
    """Read one session's manifest + verdicts and return the wire payload.

    The only disk-touching function here, and it opens two JSONL files for
    reading. It never opens the audio, never writes, and never creates the
    session directory -- an absent manifest is an empty batch, not an error.
    """
    utterances = _read_jsonl(os.path.join(session_dir, "utterances.jsonl"))
    corrections = _read_jsonl(os.path.join(session_dir, "corrections.jsonl"))
    already = already_reviewed(corrections)
    pool = _dedupe(eligible_rows(utterances, already))
    segments = sample_segments(
        utterances, already, limit=limit,
        seed=seed if seed is not None else os.path.basename(session_dir.rstrip(os.sep)),
    )
    return {
        "segments": [to_wire(row) for row in segments],
        # What is left to review after this batch, so the UI can say "10 of 43"
        # honestly instead of implying the meeting is done.
        "eligible": len(pool),
        "verified": len(already),
    }


def corpus_total(session_dirs: list[str]) -> int:
    """How many verified lines exist across every meeting on this machine.

    The single number that makes the step worth doing: at ten a meeting the
    owner is building the only labeled KO-EN manufacturing-meeting corpus there
    is, and "128 verified lines" is the evidence of that. Best-effort by
    design -- a directory that cannot be read contributes zero rather than
    failing the wrap-up.
    """
    total = 0
    for directory in session_dirs:
        total += len(already_reviewed(
            _read_jsonl(os.path.join(directory, "corrections.jsonl"))))
    return total
