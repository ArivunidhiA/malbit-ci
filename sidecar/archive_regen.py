"""Archive regeneration at Stop -- item 62, plan 12 (2026-08-19), WP-A1-A6.

At Stop, three things are true that were not true live: (a) the whole
session's canonical audio is on disk, (b) offline diarization can produce
final speaker boundaries/count, (c) a meeting-level language signal exists
that no single utterance had access to. This module rebuilds a more accurate
ARCHIVAL record from those three facts, at zero cost to the live budget --
never touching the live record itself.

Gated end-to-end behind MALBIT_ARCHIVE_REGEN (default "0", off). See
`archive_regen_enabled()` / `run()`.

INVARIANT (the task's own explicitly flagged hazard, docs/plans/2026-08-19/
12-archive-regeneration.md §5.1-5.2): `transcript.txt` and `utterances.jsonl`
are NEVER opened for writing anywhere in this module, under any
circumstance, by design -- not "usually," never. This module only ever
reads them and writes two NEW files: `transcript_archive.txt` and
`archive_manifest.json`. `sidecar/tests/test_archive_regen.py` pins this
with a real byte-identical-before/after assertion across a full `run()`
against a [omitted] session directory, not merely this docstring.

Design summary (full reasoning in the plan doc):
  * WP-A1 `assess_session()` -- a pure, no-model function over already-
    on-disk evidence (utterances.jsonl's language distribution, diarization's
    speaker count, asr_drops.jsonl's collapse-drop rate, optional
    capture_align_trace.jsonl) that classifies a session "high_trust" or
    "low_trust" and recommends whether regeneration is even worth running.
  * WP-A2 (+A6 folded in) `regenerate_utterances()` -- per-utterance re-decode
    over EXISTING utterance boundaries (no re-segmentation), reusing
    `StreamingSTT.decode_with_forced_language` -- the exact primitive the
    revisable tail (item 9b) already uses in production, just looped over a
    whole saved session instead of a live 2-utterance tail. High-trust
    sessions force the session's majority language; low-trust sessions
    decode BOTH "ko" and "en" and pick by content evidence. An utterance
    whose regenerated text normalizes identically to its live text is
    recorded `changed: False` (WP-A6) and excluded from delta re-translation.
  * WP-A5 `retranslate_changed()` -- re-runs the EXISTING live per-utterance
    MT path (never a second whole-session MT pass) for exactly the utterances
    WP-A2/A6 marked changed.
  * WP-A3 `write_archive()` -- atomically writes the two new files. Never
    touches transcript.txt/utterances.jsonl.
  * `run()` -- the WP-A1->A2->A5->A3 production orchestrator
    `post_job_runner.run_archive` calls. Constructs REAL, heavy resources
    (a `StreamingSTT` on `mlx-community/whisper-large-v3-mlx`, the real
    terminology engine, the real live translator) -- this is genuinely a
    real-model-loading, real-audio-I/O code path. This wave's own automated
    tests never call `run()` with its real defaults; they call
    assess_session/regenerate_utterances/retranslate_changed/write_archive
    directly with fakes (matching sidecar/tests/test_revisable_tail.py's own
    `_FakeMLX` precedent), and exercise `run()`'s ORCHESTRATION only via
    injected factories. A real end-to-end run against a real saved session
    is an explicit MANUAL verification step (plan §9), not something a unit
    test can self-certify.
"""
from __future__ import annotations

import datetime as _datetime
import json
import os
import re
from collections import Counter
from pathlib import Path

from malbit_config import translation_engine

SCHEMA_VERSION = 1

# The non-turbo large-v3 model -- checklist items 0d/0e found this beats the
# shipped turbo model on degraded audio; already the mlx-community repo the
# rest of this codebase's large-v3 references use (learning/silver_pass.py,
# eval/build_real_eval.py, eval/stt_model_ab_real_sessions.py). 2.9 GB,
# already cached on this machine -- see the plan's §1.1/§2.
LARGE_V3_MODEL_REPO = "mlx-community/whisper-large-v3-mlx"

# ---------------------------------------------------------------------------
# WP-A1 -- session risk assessment
# ---------------------------------------------------------------------------

# Provisional, conservative constants (plan §3.2's own "owner-decision flag"
# note: real calibration against real sessions is WP-A7's job, explicitly
# NOT asserted here as final -- this ships the MECHANISM with initial
# constants and a force-override for testing, exactly as the plan specifies).
UNANIMITY_COLLAPSE_THRESHOLD = 0.97
MULTI_SPEAKER_THRESHOLD = 2
DROP_FRACTION_LOW_TRUST_THRESHOLD = 0.15
SKIP_UNANIMITY_THRESHOLD = 0.99
SKIP_DROP_FRACTION_THRESHOLD = 0.02

# Item 18 / §3.2's own naming: the two asr_drops.jsonl reasons that indicate
# a real-speech collapse (a decode that never produced usable text), not an
# ordinary/benign VAD-gate rejection of actual silence.
COLLAPSE_DROP_REASONS = frozenset({"degenerate", "audio_gate:silero_no_speech"})

_SPEAKERS_DETECTED_RE = re.compile(r"^Speakers detected:\s*(\d+)")


def _read_jsonl(path, *, input_opener=None) -> list[dict]:
    """Best-effort JSONL reader: a missing file, an unreadable file, or a
    malformed line are all treated as "no evidence available" rather than an
    error -- WP-A1's own acceptance criterion (c): missing optional inputs
    degrade gracefully, never raise."""
    rows: list[dict] = []
    try:
        with (input_opener(Path(path).name) if input_opener is not None
              else open(path, encoding="utf-8")) as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    except OSError:
        return []
    return rows


def _diarization_speaker_count(session_dir, *, input_opener=None) -> int | None:
    """Reads only diarization.txt's own first line (`format_timeline`'s
    `"Speakers detected: N"` header, sidecar/diarize.py:518) rather than
    re-running diarization or reaching into its internal cluster_stats --
    the durable file IS the authoritative projection (§2). None (not 0) when
    the file is absent/unreadable/unparseable -- "unavailable" and "zero
    speakers found" are different facts and must not be conflated."""
    path = os.path.join(str(session_dir), "diarization.txt")
    try:
        with (input_opener("diarization.txt") if input_opener is not None
              else open(path, encoding="utf-8")) as handle:
            first_line = handle.readline()
    except OSError:
        return None
    match = _SPEAKERS_DETECTED_RE.match(first_line.strip())
    if not match:
        return None
    return int(match.group(1))


def _capture_align_signal(session_dir, *, input_opener=None) -> dict | None:
    """Optional signal (MALBIT_CAPTURE_ALIGN_TRACE is off by default --
    docs/CONTRACTS.md). Absence is not evidence of health, only unavailable
    evidence (plan §3.2) -- returns None, and the caller must not treat that
    as "capture was clean." Schema: {ts_ms, channel, sequence, start_sample,
    expected, cursor_before, delta, prepend_samples, drop_samples} per row,
    docs/CONTRACTS.md's MALBIT_CAPTURE_ALIGN_TRACE entry."""
    path = os.path.join(str(session_dir), "capture_align_trace.jsonl")
    rows = _read_jsonl(path, input_opener=input_opener)
    if not rows:
        return None
    drop_samples = sum(
        int(row.get("drop_samples") or 0) for row in rows
        if isinstance(row.get("drop_samples"), (int, float)))
    prepend_samples = sum(
        int(row.get("prepend_samples") or 0) for row in rows
        if isinstance(row.get("prepend_samples"), (int, float)))
    return {"rows": len(rows), "drop_samples": drop_samples,
            "prepend_samples": prepend_samples}


def archive_regen_enabled(env: dict | None = None) -> bool:
    """The MALBIT_ARCHIVE_REGEN master flag (default "0", off). This is the
    ONE flag every part of this [omitted]ture is behind -- checked explicitly by
    `run()` before any real work happens, so a manual `post_job_runner.py
    archive DIR` invocation (today the only way "archive" gets scheduled at
    all -- see this module's own module docstring and the plan 12
    implementation report's known-gap note on seal-time enqueueing) cannot
    silently produce a real archive with the master switch off."""
    from config import saved_post_job_preference

    key = "MALBIT_ARCHIVE_REGEN"
    configured = env.get(key) if env is not None else saved_post_job_preference(key)
    value = (configured or "0").strip().lower()
    return value not in ("0", "false", "", "off")


def assess_session(session_dir: str, *, input_opener=None) -> dict:
    """WP-A1: `assess_session(session_dir) -> dict`. Pure function over
    already-on-disk data -- no models, no I/O beyond reading utterances.jsonl/
    diarization.txt/asr_drops.jsonl/capture_align_trace.jsonl (the last
    optional). Never raises.

    Returns {"trust": "high"|"low", "recommend_regen": bool,
    "reasons": [...], "signals": {...}} -- written into
    archive_manifest.json's header even when regeneration is skipped (§6),
    so a skipped session still has a recorded, inspectable reason.
    """
    session_dir = str(session_dir)
    utterances = _read_jsonl(os.path.join(session_dir, "utterances.jsonl"), input_opener=input_opener)

    lang_counts = Counter(
        row.get("lang") for row in utterances
        if isinstance(row.get("lang"), str) and row.get("lang"))
    total_lang = sum(lang_counts.values())
    if total_lang:
        majority_lang, majority_count = lang_counts.most_common(1)[0]
        unanimity = majority_count / total_lang
    else:
        majority_lang, unanimity = None, None

    speaker_count = _diarization_speaker_count(session_dir, input_opener=input_opener)

    drops = _read_jsonl(os.path.join(session_dir, "asr_drops.jsonl"), input_opener=input_opener)
    collapse_drops = sum(
        1 for row in drops if row.get("drop_reason") in COLLAPSE_DROP_REASONS)
    attempts = collapse_drops + len(utterances)
    drop_fraction = (collapse_drops / attempts) if attempts else 0.0

    capture_align = _capture_align_signal(session_dir, input_opener=input_opener)

    signals = {
        "utterance_count": len(utterances),
        "majority_lang": majority_lang,
        "lang_unanimity": unanimity,
        "speaker_count": speaker_count,
        "collapse_drop_count": collapse_drops,
        "collapse_drop_fraction": round(drop_fraction, 4),
        "capture_align": capture_align,
    }

    reasons: list[str] = []
    trust = "high"
    if not utterances:
        reasons.append("no_utterances")
    # Item 0c/17's own finding, the 17-Aug-shaped collapse signature: a
    # session diarization finds multiple real speakers, but ASR agreed on
    # ONE language, confidently, for nearly every utterance. This [omitted]s NOT
    # say what the correct language is -- only that the live tags are not
    # trustworthy (plan §3.2).
    if (unanimity is not None and unanimity >= UNANIMITY_COLLAPSE_THRESHOLD
            and speaker_count is not None and speaker_count >= MULTI_SPEAKER_THRESHOLD):
        trust = "low"
        reasons.append("unanimous_language_multiple_diarized_speakers")
    if drop_fraction >= DROP_FRACTION_LOW_TRUST_THRESHOLD:
        trust = "low"
        reasons.append("high_collapse_drop_rate")
    if capture_align is not None and capture_align["drop_samples"] > 0:
        trust = "low"
        reasons.append("capture_sample_drops_recorded")

    # §6's session-level "don't redo work that's already fine" gate. Advisory
    # only in this first version (this plan ships the gate COMPUTING its
    # recommendation, never auto-skipping on it) -- see run()/write_archive.
    if not utterances:
        recommend_regen = False
    elif trust == "low":
        recommend_regen = True
    else:
        recommend_regen = not (
            unanimity is not None and unanimity >= SKIP_UNANIMITY_THRESHOLD
            and drop_fraction <= SKIP_DROP_FRACTION_THRESHOLD
        )

    return {
        "trust": trust,
        "recommend_regen": recommend_regen,
        "reasons": reasons,
        "signals": signals,
    }


# ---------------------------------------------------------------------------
# WP-A2 (+ WP-A6 folded in) -- per-utterance re-decode engine
# ---------------------------------------------------------------------------

_PUNCT_WS_RE = re.compile(r"[\s.,!?;:\"'`()\[\]{}~\-–—…]+")
_HANGUL_RE = re.compile(r"[가-힣]")


def _normalize_for_comparison(text: str | None) -> str:
    return _PUNCT_WS_RE.sub(" ", (text or "")).strip().lower()


def utterance_text_changed(prior_text: str | None, candidate_text: str | None) -> bool:
    """WP-A6: conservative unchanged-utterance skip. Exact match after
    whitespace/punctuation normalization is the ONLY thing that counts as
    unchanged -- "close but not identical" still counts as changed (erring
    toward re-translating more rather than silently keeping a subtly
    different sentence's stale translation, per the plan's own stated
    threshold choice). A decode failure (`candidate_text is None`) is never
    reported as "changed" -- nothing NEW is being claimed in that case, the
    prior text is simply kept as-is."""
    if candidate_text is None:
        return False
    return _normalize_for_comparison(prior_text) != _normalize_for_comparison(candidate_text)


def _hangul_ratio(text: str | None) -> float:
    if not text:
        return 0.0
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if _HANGUL_RE.match(c)) / len(letters)


def _pick_dual_candidate(ko_result, en_result, *, prior_lang: str | None):
    """Plan §3.2 point 2 (low-trust path): pick between the forced-ko and
    forced-en decodes of the SAME audio by content evidence. Each candidate
    already passed `decode_with_forced_language`'s own script-evidence gate
    (Hangul present for a ko adoption, a confident Latin sentence for en) or
    is None if it didn't -- so the common case here is exactly one of the
    two being None, which is not really a "pick" at all. Returns
    (text, lang, avg_logprob, no_speech_prob), or all-None if neither
    candidate survived its own gate."""
    if ko_result is None and en_result is None:
        return None, None, None, None
    if en_result is None:
        text, avg_logprob, no_speech_prob = ko_result
        return text, "ko", avg_logprob, no_speech_prob
    if ko_result is None:
        text, avg_logprob, no_speech_prob = en_result
        return text, "en", avg_logprob, no_speech_prob

    # Both candidates independently passed their own script gate -- rare
    # (code-switched speech), but real. Prefer higher (less negative)
    # avg_logprob; fall back to Hangul-ratio majority, then the utterance's
    # PRIOR live tag only as the final tiebreak (never as the primary
    # signal -- that would just reintroduce the live tag's own possible
    # error, exactly what this whole path exists to correct).
    ko_text, ko_logprob, ko_nsp = ko_result
    en_text, en_logprob, en_nsp = en_result
    if ko_logprob is not None and en_logprob is not None and ko_logprob != en_logprob:
        return (ko_text, "ko", ko_logprob, ko_nsp) if ko_logprob > en_logprob \
            else (en_text, "en", en_logprob, en_nsp)
    if _hangul_ratio(ko_text) >= 0.5:
        return ko_text, "ko", ko_logprob, ko_nsp
    if prior_lang == "ko":
        return ko_text, "ko", ko_logprob, ko_nsp
    return en_text, "en", en_logprob, en_nsp


def _dual_decode(stt_engine, audio, *, prior_lang: str | None, term_engine=None):
    """Decode `audio` forced BOTH "ko" and "en" and pick by content evidence
    (`_pick_dual_candidate`) -- the low-trust-session path, factored out so
    it can ALSO be used, per-utterance, for a minority-tagged utterance
    inside an otherwise high-trust session (see `regenerate_utterances`'s
    own high-trust branch: bug-fix note below). Returns (text, lang,
    avg_logprob, no_speech_prob), matching `_pick_dual_candidate`'s own
    return shape."""
    ko_result = stt_engine.decode_with_forced_language(
        audio, "ko", term_engine=term_engine)
    en_result = stt_engine.decode_with_forced_language(
        audio, "en", term_engine=term_engine)
    return _pick_dual_candidate(ko_result, en_result, prior_lang=prior_lang)


def regenerate_utterances(
    session_dir: str,
    trust_verdict: dict,
    stt_engine,
    *,
    term_engine=None,
    load_audio=None,
    input_opener=None,
) -> list[dict]:
    """WP-A2 (+A6 folded in): `regenerate_utterances(session_dir,
    trust_verdict) -> list[dict]`.

    For each row in utterances.jsonl (in file order, no re-segmentation --
    plan §3.1), slices the session's saved audio at that row's OWN
    [audio_start, audio_end) span (using the shared
    `archive_audio` channel-resolution and slicing logic) and calls `stt_engine.decode_with_forced_language`
    -- the identical primitive the live revisable tail (item 9b) already
    uses in production. `stt_engine` is an explicit, REQUIRED parameter
    (never constructed internally) so tests can hand this a fake
    (`_FakeMLX`-backed) instance without ever loading a real model; see
    `build_stt_engine` for the real, heavy production constructor.

    High-trust sessions force the session's majority language for every
    utterance whose OWN prior_lang agrees with that majority (or has no
    known language to disagree with) -- a single decode. An utterance
    already tagged the MINORITY language inside an otherwise high-trust
    session is exactly where a session-level majority vote is least
    trustworthy for that one row, so it is routed through the same
    dual-decode-and-pick-by-content-evidence path as low-trust sessions
    (`_dual_decode`/`_pick_dual_candidate`) instead of being blindly forced
    to the majority language. Low-trust sessions decode BOTH "ko" and "en"
    for every utterance and pick by content evidence -- roughly double the
    ASR cost, but only for the rare low-trust session (plan §4) or the
    minority-tagged rows of an otherwise-cheap high-trust session (2026-08-20
    bug fix, see the inline comment at the call site).

    Constants: greedy decode only (temperature=0.0), no logprob-triggered
    fallback ladder -- `decode_with_forced_language` itself already fixes
    these (matching WP-S11's own decode precondition and item 0f's finding);
    this function [omitted]s not re-specify them, it just never calls anything
    else.
    """
    if load_audio is None:
        from archive_audio import load_audio_slice as load_audio

    session_path = Path(session_dir)
    utterances = _read_jsonl(session_path / "utterances.jsonl", input_opener=input_opener)
    high_trust = trust_verdict.get("trust") != "low"
    majority_lang = (trust_verdict.get("signals") or {}).get("majority_lang")

    rows: list[dict] = []
    for utterance in utterances:
        channel = utterance.get("channel") or "mic"
        prior_lang = utterance.get("lang")
        prior_text = utterance.get("asr_text") or ""
        prior_translation = utterance.get("mt_text") or ""
        audio_start = utterance.get("audio_start")
        audio_end = utterance.get("audio_end")

        base = {
            "utt_id": utterance.get("id"),
            "channel": channel,
            "prior_lang": prior_lang,
            "prior_text": prior_text,
            "speaker": utterance.get("speaker"),
            "wall_ts": utterance.get("wall_ts"),
            "audio_start": audio_start,
            "audio_end": audio_end,
            "translation": prior_translation,
            "mt_rerun": False,
        }

        valid_span = (
            isinstance(audio_start, (int, float))
            and isinstance(audio_end, (int, float))
            and audio_end > audio_start
        )
        audio = (
            load_audio(session_path, channel, float(audio_start), float(audio_end))
            if valid_span else None
        )
        if audio is None or not len(audio):
            rows.append({
                **base, "decoded_lang": None, "text": prior_text,
                "changed": False,
                "skip_reason": "no_audio_span" if not valid_span else "audio_unavailable",
                "avg_logprob": None, "no_speech_prob": None,
            })
            continue

        # Bug fix (2026-08-20 red-team review): a high-trust session's
        # majority_lang is a SESSION-level signal -- it says nothing about
        # any one utterance. Before this fix, `lang = majority_lang or
        # prior_lang or "en"` forced EVERY row to majority_lang, because
        # majority_lang is truthy whenever any utterance has a known
        # language -- prior_lang was dead code, never reached. A genuinely
        # bilingual meeting (e.g. 65% en / 35% ko) trips none of
        # assess_session's low-trust checks, so its minority-language rows
        # -- already correctly tagged live -- got silently forced through
        # the WRONG language's decode. `decode_with_forced_language`'s own
        # script gate [omitted]s not catch this: a forced-wrong-language decode
        # can still fabricate a fluent, script-correct sentence in the
        # forced language (checklist item 11's real example). Only the rows
        # where the utterance's OWN prior_lang agrees with majority_lang (or
        # has no known language to disagree with) take the cheap single-
        # decode shortcut; a prior_lang that is a KNOWN language and
        # DISAGREES with majority_lang is routed through the same
        # dual-decode + content-evidence path low-trust sessions use, so the
        # protection lands exactly where the risk concentrates.
        minority_tagged = (
            high_trust
            and prior_lang in ("ko", "en")
            and majority_lang in ("ko", "en")
            and prior_lang != majority_lang
        )
        if high_trust and not minority_tagged:
            lang = majority_lang or prior_lang or "en"
            result = stt_engine.decode_with_forced_language(
                audio, lang, term_engine=term_engine)
            if result is None:
                candidate_text, decoded_lang, avg_logprob, no_speech_prob = None, None, None, None
            else:
                candidate_text, avg_logprob, no_speech_prob = result
                decoded_lang = lang
        else:
            candidate_text, decoded_lang, avg_logprob, no_speech_prob = _dual_decode(
                stt_engine, audio, prior_lang=prior_lang, term_engine=term_engine)

        changed = utterance_text_changed(prior_text, candidate_text)
        rows.append({
            **base,
            "decoded_lang": decoded_lang,
            "text": candidate_text if candidate_text is not None else prior_text,
            "changed": changed,
            "skip_reason": None if candidate_text is not None else "decode_failed",
            "avg_logprob": avg_logprob,
            "no_speech_prob": no_speech_prob,
        })
    return rows


def build_stt_engine(term_engine):
    """Real, HEAVY constructor: loads `LARGE_V3_MODEL_REPO` via
    `StreamingSTT.__init__` (which runs warmup synchronously). Production /
    manual-verification only -- see this module's own docstring's WP-A2
    testing note. Never called by this wave's automated test suite."""
    from stt import StreamingSTT

    return StreamingSTT(
        model_repo=LARGE_V3_MODEL_REPO,
        whisper_prompt=term_engine.get_whisper_prompt() if term_engine else "",
        debug=False,
        term_engine=term_engine,
    )


# ---------------------------------------------------------------------------
# WP-A5 -- delta-only re-translation
# ---------------------------------------------------------------------------

def retranslate_changed(rows: list[dict], translator, *, term_engine=None) -> list[dict]:
    """WP-A5: re-runs the EXISTING live per-utterance MT path
    (`translator.translate_stream`, the real protect->translate->restore
    terminology engine when a real translator is supplied) for exactly the
    rows WP-A2/A6 marked `changed` -- never a second whole-session MT pass
    (plan §3.4). Every other row's `translation` stays the original live MT
    output untouched, so the archive stays internally consistent: a line is
    either fully-regenerated (new source text AND a fresh translation of it)
    or fully-original, never a stale translation paired with new source
    text.

    `term_engine` is accepted for signature symmetry with the rest of this
    module and forward-compatibility (a future translator could want it
    directly); the shipped translator classes already close over their own
    term_engine at construction (`build_translator(term_engine, ...)`), so
    it is not passed into `translate_stream` itself, matching the existing
    live call shape (post_job_runner.py's own `run_finalize`).
    """
    from translate import is_untranslated_final

    out: list[dict] = []
    for row in rows:
        row = dict(row)
        lang = row.get("decoded_lang") or row.get("prior_lang") or "en"
        direction = "ko-en" if lang == "ko" else "en-ko"
        # A live line retired as the untranslated sentinel is refilled even when
        # its text did not change: "…" is a failure marker, not a translation.
        refill = bool(row.get("text")) and bool(row.get("translation")) and is_untranslated_final(
            row["text"], row["translation"], direction)
        if (row.get("changed") or refill) and row.get("text"):
            translation = ""
            try:
                for partial in translator.translate_stream(row["text"], direction):
                    translation = partial
            except Exception:
                translation = ""
            if translation and not is_untranslated_final(row["text"], translation, direction):
                row["translation"] = translation
                row["mt_rerun"] = True
            # else: MT failed or produced a sentinel -- keep the prior live
            # translation (row["translation"] already holds it) rather than
            # write a known-bad one; mt_rerun stays False, which honestly
            # records in the manifest that this line's translation is still
            # the OLD one paired with NEW source text.
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# WP-A3 -- archive file + manifest writer
# ---------------------------------------------------------------------------

def _utc_now_iso() -> str:
    return _datetime.datetime.now(_datetime.timezone.utc).isoformat()


def _atomic_write_text(path: Path, text: str, *, output_writer=None) -> None:
    if output_writer is not None:
        output_writer(path.name, text.encode("utf-8"))
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as output:
        output.write(text)
        output.flush()
        os.fsync(output.fileno())
    # 2026-08-22 (found live, real 17-Aug archive regeneration): open(...,
    # "w") uses the process umask (0o644) -- transcript_archive.txt and
    # archive_manifest.json both hold real meeting content (real na[omitted],
    # real translations). Same privacy class and same fix as AU-06 /
    # minutes.py's write_docx / post_job_runner.py's _atomic_write.
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def _atomic_write_json(path: Path, obj: dict, *, output_writer=None) -> None:
    _atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        output_writer=output_writer)


def write_archive(session_dir: str, assessment: dict, rows: list[dict],
                   *, generated_at: str | None = None, output_writer=None) -> dict:
    """WP-A3: writes `<session_dir>/transcript_archive.txt` (§5.2's format --
    `_format_transcript_line`-compatible: two lines per utterance, an
    `[HH:MM:SS] Speaker (lang): text` / `    -> translation` pair, parseable
    by the existing, UNMODIFIED `summarize.parse_transcript`) and
    `<session_dir>/archive_manifest.json` (§5.3's `schema_version: 1`,
    per-utterance before/after + trust tier + MT-rerun flag, session-level
    verdict). Both writes are atomic (tmp + os.replace, the established
    pattern every other durable write in this codebase uses).

    NEVER touches transcript.txt or utterances.jsonl -- this function [omitted]s
    not even import a name that could write either one. Enforced by a
    dedicated test (test_archive_regen.py) asserting mtime+content
    byte-identical across a full `run()`, not merely this docstring.
    """
    session_path = Path(session_dir)
    generated_at = generated_at or _utc_now_iso()
    trust = assessment.get("trust", "high")
    # §5.4: a small closed enum, plain-language, machine-readable -- no
    # manual "prepend the label" step (WP-S11's precedent this plan
    # explicitly declines to inherit, §1.2/§5.4).
    label = "high_trust" if trust != "low" else "low_trust_reviewed"

    lines = [
        f"# Malbit archive regeneration -- {label} -- generated {generated_at}",
        "",
    ]
    manifest_utterances = []
    changed_count = 0
    mt_rerun_count = 0
    for row in rows:
        wall_ts = row.get("wall_ts") or "00:00:00"
        speaker = row.get("speaker") or "Unknown"
        lang = row.get("decoded_lang") or row.get("prior_lang") or "en"
        text = row.get("text") or ""
        translation = row.get("translation") or ""
        lines.append(f"[{wall_ts}] {speaker} ({lang}): {text}")
        lines.append(f"    -> {translation}")

        changed = bool(row.get("changed"))
        mt_rerun = bool(row.get("mt_rerun"))
        if changed:
            changed_count += 1
        if mt_rerun:
            mt_rerun_count += 1
        manifest_utterances.append({
            "utt_id": row.get("utt_id"),
            "channel": row.get("channel"),
            "prior_lang": row.get("prior_lang"),
            "decoded_lang": row.get("decoded_lang"),
            "prior_text": row.get("prior_text"),
            "text": text,
            "changed": changed,
            "skip_reason": row.get("skip_reason"),
            "avg_logprob": row.get("avg_logprob"),
            "no_speech_prob": row.get("no_speech_prob"),
            "translation": translation,
            "mt_rerun": mt_rerun,
        })

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at,
        "model_repo": LARGE_V3_MODEL_REPO,
        "trust_verdict": trust,
        "trust_label": label,
        "recommend_regen": assessment.get("recommend_regen"),
        "assessment_reasons": assessment.get("reasons", []),
        "assessment_signals": assessment.get("signals", {}),
        "utterance_count": len(rows),
        "changed_count": changed_count,
        "mt_rerun_count": mt_rerun_count,
        "utterances": manifest_utterances,
    }

    _atomic_write_text(session_path / "transcript_archive.txt", "\n".join(lines) + "\n",
        output_writer=output_writer)
    _atomic_write_json(session_path / "archive_manifest.json", manifest, output_writer=output_writer)
    return manifest


# ---------------------------------------------------------------------------
# Production orchestrator -- the ONE function post_job_runner.run_archive calls
# ---------------------------------------------------------------------------

def run(
    session_dir: str,
    *,
    term_engine_factory=None,
    stt_engine_factory=None,
    translator_factory=None,
    output_writer=None,
    input_opener=None,
    load_audio=None,
) -> dict:
    """WP-A1 -> WP-A2(+A6) -> WP-A5 -> WP-A3, in that dependency order
    (plan §10). Every heavy resource (the real large-v3 `StreamingSTT`, the
    real terminology engine, the real live MT translator) is constructed
    HERE, and only here, via lazily-imported factories -- never at this
    module's import time, matching every other `run_<kind>` function in
    `post_job_runner.py`'s own lazy-import discipline.

    Refuses (raises) when `MALBIT_ARCHIVE_REGEN` is off -- this is currently
    the ONLY gate in the system for the manual-CLI invocation path (see this
    module's docstring's note on seal-time enqueueing), so it must fail
    loudly rather than silently produce a real archive with the master
    switch at its default.

    `*_factory` parameters exist so tests can exercise this orchestration
    (call order, flag gating, data flowing from one stage into the next)
    with fakes for the two genuinely heavy stages (STT, translator) while
    still using a real `TerminologyEngine` (cheap, local-file-only, already
    constructed directly in tests throughout this codebase) -- this wave's
    test suite never lets a real model load.
    """
    if not archive_regen_enabled():
        raise RuntimeError(
            "MALBIT_ARCHIVE_REGEN is off (default 0) -- archive regeneration "
            "is disabled; set MALBIT_ARCHIVE_REGEN to \"1\" in config.json to run this job")

    if term_engine_factory is None:
        from terminology import TerminologyEngine

        term_engine_factory = TerminologyEngine
    if stt_engine_factory is None:
        stt_engine_factory = build_stt_engine
    if translator_factory is None:
        from translate import build_translator as _build_translator

        def translator_factory(term_engine):
            return _build_translator(
                term_engine, translation_engine())

    term_engine = term_engine_factory()
    assessment = assess_session(session_dir, input_opener=input_opener)
    stt_engine = stt_engine_factory(term_engine)
    rows = regenerate_utterances(
        session_dir, assessment, stt_engine, term_engine=term_engine,
        input_opener=input_opener, load_audio=load_audio)
    translator = translator_factory(term_engine)
    rows = retranslate_changed(rows, translator, term_engine=term_engine)
    return write_archive(session_dir, assessment, rows, output_writer=output_writer)
