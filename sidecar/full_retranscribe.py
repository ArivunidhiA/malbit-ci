"""Full re-transcription: the post-Stop "full_retranscribe" job.

The live transcript is cut line by line, so it loses context at every cut and
drops lines. After recording stops (and after minutes/open items, which never wait for
it), each recorded channel is decoded with the session's dominant language in
one call per voiced chunk of at most ``CHUNK_MAX_SEC`` (long silence skipped),
and the result is written to ``transcript_full.jsonl``. Minutes and open items
read that file when it exists (see ``render_for_documents`` /
``open_item_lines``) and use the live text when it does not (flag off, no
audio, mixed language, job failed, or the documents already ran).

Never touched here: ``utterances.jsonl``, ``transcript.txt`` and the audio.
The output is a new file, written atomically, so a failed decode leaves no
partial result. Everything stays on-device.

Flag: ``MALBIT_FULL_RETRANSCRIBE`` (default on; "0"/"false"/"off" disables).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import re
import time
import uuid
from collections import Counter
from pathlib import Path

import term_repair

FULL_TRANSCRIPT_NAME = "transcript_full.jsonl"
FLAG = "MALBIT_FULL_RETRANSCRIBE"
SCHEMA_VERSION = 1
# Forcing one language over a genuinely bilingual channel garbles the minority
# language, so a channel whose dominant live language is weaker than this is
# left on the live text.
MIN_DOMINANT_SHARE = 0.6
MAX_FILE_BYTES = 256 * 1024 * 1024
CHANNELS = ("mic", "system")
SAMPLE_RATE = 16_000
# One decode call per voiced stretch of at most this many minutes; a silent
# stretch longer than SILENCE_SKIP_SEC is never decoded.
CHUNK_MAX_SEC = 10 * 60.0
SILENCE_SKIP_SEC = 20.0
# Frame RMS at or below this counts as silence (-54 dBFS). Low on
# purpose: a noisy room is simply decoded, speech is never skipped.
_SILENCE_RMS = 0.002
_FRAME_SEC = 0.1
_EDGE_PAD_SEC = 1.0
_CUT_SEARCH_SEC = 20.0
# The translation of the whole recording is a nicety (documents run from the
# text); it gets this long, the rest stays untranslated.
TRANSLATE_BUDGET_SEC = 60.0
_HANGUL = re.compile(r"[가-힣ᄀ-ᇿ㄰-㆏]")
_NEAR_GAP_SEC = 2.0


def full_retranscribe_enabled(env: dict | None = None) -> bool:
    """Default ON. Environment (or the given mapping) wins over config.json."""
    value = (env if env is not None else os.environ).get(FLAG)
    if value is None and env is None:
        try:
            from config import saved_post_job_preference

            value = saved_post_job_preference(FLAG)
        except Exception:
            value = None
    return (value if value is not None else "1").strip().lower() not in (
        "0", "false", "", "off")


def seed_status() -> str:
    """The seal-time `post_jobs["full_retranscribe"]` value."""
    if sys.platform == "win32" and not os.environ.get(FLAG):
        return "disabled"  # the decoder below is MLX, which Windows does not have
    return "deferred" if full_retranscribe_enabled() else "disabled"


# ---------------------------------------------------------------------------
# Reading the live rows
# ---------------------------------------------------------------------------

def _jsonl_rows(text: str) -> list[dict]:
    rows = []
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _live_rows(session_dir, text: str | None = None) -> list[dict]:
    if text is not None:
        return _jsonl_rows(text)
    try:
        return _jsonl_rows(
            (Path(session_dir) / "utterances.jsonl").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return []


def dominant_language(rows: list[dict], channel: str | None = None):
    """(lang, share) of the live rows' languages ('ko'/'en' only), or (None, 0)."""
    counts = {"ko": 0, "en": 0}
    for row in rows:
        if channel is not None and (row.get("channel") or "mic") != channel:
            continue
        if row.get("lang") in counts and (row.get("asr_text") or "").strip():
            counts[row["lang"]] += 1
    total = sum(counts.values())
    if not total:
        return None, 0.0
    lang = max(counts, key=counts.get)
    return lang, counts[lang] / total


# ---------------------------------------------------------------------------
# Decode
# ---------------------------------------------------------------------------

def _mlx_transcribe(audio, language):
    """Whole-channel decode with the same turbo model the live path uses."""
    import mlx_whisper
    from stt import MODEL_REPO

    result = mlx_whisper.transcribe(
        audio, path_or_hf_repo=MODEL_REPO, language=language,
        condition_on_previous_text=False)
    return [
        {"start": s.get("start"), "end": s.get("end"),
         "text": (s.get("text") or "").strip(),
         "avg_logprob": s.get("avg_logprob"),
         "no_speech_prob": s.get("no_speech_prob")}
        for s in (result.get("segments") or [])
    ]


def voiced_spans(audio, sample_rate: int = SAMPLE_RATE, *,
                 max_sec: float = CHUNK_MAX_SEC,
                 skip_sec: float = SILENCE_SKIP_SEC) -> list[tuple[int, int]]:
    """Sample spans worth decoding: silence longer than ``skip_sec`` is dropped
    and no span exceeds ``max_sec`` (cut at the quietest frame near the end)."""
    import numpy as np

    frame = max(1, int(_FRAME_SEC * sample_rate))
    count = -(-len(audio) // frame)
    if not count:
        return []
    padded = np.zeros(count * frame, dtype=np.float32)
    padded[:len(audio)] = audio
    rms = np.sqrt(np.mean(np.square(padded.reshape(count, frame)), axis=1))
    active = np.flatnonzero(rms > _SILENCE_RMS)
    if not active.size:
        return []
    breaks = np.flatnonzero(np.diff(active) * _FRAME_SEC > skip_sec) + 1
    pad = int(_EDGE_PAD_SEC / _FRAME_SEC)
    max_frames = max(1, int(max_sec / _FRAME_SEC))
    search = max(1, int(_CUT_SEARCH_SEC / _FRAME_SEC))
    spans = []
    for group in np.split(active, breaks):
        first, last = max(0, int(group[0]) - pad), min(count, int(group[-1]) + 1 + pad)
        while last - first > max_frames:
            low = max(first, first + max_frames - search)
            window = rms[low:first + max_frames]  # quietest frame, latest on ties
            cut = low + len(window) - int(np.argmin(window[::-1]))
            spans.append((first * frame, cut * frame))
            first = cut
        spans.append((first * frame, min(len(audio), last * frame)))
    return spans


def _release_model() -> None:
    """Drop the resident whisper weights before translation starts."""
    import gc

    try:
        from mlx_whisper.transcribe import ModelHolder

        ModelHolder.model = None
        ModelHolder.model_path = None
    except Exception:
        pass
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


def _segment_language(text: str, session_lang: str) -> str:
    if _HANGUL.search(text):
        return "ko"
    return "en" if re.search(r"[A-Za-z]", text) else session_lang


def keep_segment(segment: dict, session_lang: str, prompt: str | None = None) -> bool:
    """False for empty, phantom, prompt-copy or degenerate segments (the live
    path's own stt.py helpers, read-only)."""
    import stt

    text = (segment.get("text") or "").strip()
    start, end = segment.get("start"), segment.get("end")
    if not text or not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
        return False
    duration = max(0.0, float(end) - float(start))
    nsp, alp = segment.get("no_speech_prob"), segment.get("avg_logprob")
    language = _segment_language(text, session_lang)
    if stt._is_degenerate(text) or stt._is_strong_phantom(text):
        return False
    if stt._is_hallucination(text, language, duration, nsp, alp):
        return False
    if stt._is_prompt_fragment(text, prompt, nsp, alp):
        return False
    if session_lang == "ko" and language == "en" and stt.is_ko_session_english_fragment(
            text, "en", duration, primary_lang="ko", lang_prior_ko=1.0,
            prior_updates=stt.KO_SESSION_MIN_FINALS):
        return False
    return True


def map_speakers(segments: list[dict], live_rows: list[dict]) -> list[dict]:
    """Label each segment with the live row it overlaps most in time (same
    channel); failing that, the nearest live row within a couple of seconds."""
    spans: dict[str, list[tuple[float, float, dict]]] = {}
    for row in live_rows:
        start, end = row.get("audio_start"), row.get("audio_end")
        if isinstance(start, (int, float)) and isinstance(end, (int, float)) and end > start:
            spans.setdefault(row.get("channel") or "mic", []).append(
                (float(start), float(end), row))
    out = []
    for segment in segments:
        segment = dict(segment)
        candidates = spans.get(segment.get("channel") or "mic", [])
        start, end = float(segment["start"]), float(segment["end"])
        best, best_overlap, nearest, nearest_gap = None, 0.0, None, None
        for row_start, row_end, row in candidates:
            overlap = min(end, row_end) - max(start, row_start)
            if overlap > best_overlap:
                best, best_overlap = row, overlap
            gap = max(row_start - end, start - row_end, 0.0)
            if nearest_gap is None or gap < nearest_gap:
                nearest, nearest_gap = row, gap
        match = best or (nearest if nearest_gap is not None and nearest_gap <= _NEAR_GAP_SEC else None)
        segment["speaker"] = (match or {}).get("speaker") or ""
        segment["utt_id"] = (match or {}).get("id") or ""
        out.append(segment)
    return out


def _translate(translator, text: str, lang: str, *, deadline: float) -> str:
    """The existing protect->translate->restore path, validators included."""
    from translate import is_untranslated_final

    direction = "ko-en" if lang == "ko" else "en-ko"
    translation = ""
    try:
        for partial in translator.translate_stream(text, direction, deadline=deadline):
            translation = partial
    except Exception:
        return ""
    if not translation or is_untranslated_final(text, translation, direction):
        return ""
    return translation


def _live_translation(row: dict | None, text: str, lang: str, term_engine) -> str:
    """Reuse only an accepted translation of the same source and direction."""
    from translate_validators import is_untranslated_final, repair_result_request_subject

    direction = "ko-en" if lang == "ko" else "en-ko"
    if (not row or row.get("mt_untranslated") or row.get("lang") != lang
            or row.get("direction") not in (None, "", direction)
            or not (row.get("mt_text") or "").strip(".…·⋯ ")
            or is_untranslated_final(text, row["mt_text"], direction)):
        return ""
    same = " ".join((row.get("asr_text") or "").split()) == " ".join(text.split())
    if not same:
        return ""
    if lang == "ko":
        return repair_result_request_subject(text, row["mt_text"], term_engine.protect_request(text))
    return row["mt_text"]


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def run(
    session_dir: str,
    *,
    transcriber=None,
    translator_factory=None,
    term_engine_factory=None,
    release=None,
    load_audio=None,
    writer=None,
    clock=time.monotonic,
) -> dict:
    """Decode each recorded channel once, translate, write transcript_full.jsonl.

    Returns a small status dict. ``skipped``/``disabled`` results write nothing
    (documents then use the live text). A decode failure raises, leaving no file.
    """
    if not full_retranscribe_enabled():
        return {"status": "disabled"}
    session = Path(session_dir)
    live = _live_rows(session)
    if load_audio is None:
        from archive_audio import channel_audio_path, load_audio_slice

        def load_audio(directory, channel):
            if channel_audio_path(directory, channel) is None:
                return None
            return load_audio_slice(directory, channel, 0.0, 1e9, pad_sec=0.0)
    transcriber = transcriber or _mlx_transcribe

    segments: list[dict] = []
    reason = "no_audio"
    session_lang, _share = dominant_language(live)
    for channel in CHANNELS:
        lang, share = dominant_language(live, channel)
        if lang is None:
            lang, share = session_lang, 1.0 if session_lang else 0.0
        if lang is None:
            continue
        audio = load_audio(session, channel)
        if audio is None or not len(audio):
            continue
        if share < MIN_DOMINANT_SHARE:
            reason = "mixed_language"
            continue
        # One decode per voiced stretch (the model stays resident across them);
        # silent stretches are skipped. Audio is released before the next channel.
        for first, last in voiced_spans(audio):
            offset = first / SAMPLE_RATE
            for raw in transcriber(audio[first:last], lang):
                if not keep_segment(raw, lang):
                    continue
                text = raw["text"].strip()
                segment_lang = _segment_language(text, lang)
                if segment_lang == "ko":
                    text = term_repair.repair(text)
                segments.append({
                    "channel": channel, "lang": segment_lang,
                    "start": round(float(raw["start"]) + offset, 3),
                    "end": round(float(raw["end"]) + offset, 3),
                    "text": text,
                    "avg_logprob": raw.get("avg_logprob"),
                    "no_speech_prob": raw.get("no_speech_prob"),
                })
        audio = None
    (release or _release_model)()
    if not segments:
        return {"status": "skipped", "reason": reason}

    segments.sort(key=lambda s: (s["start"], s["channel"]))
    segments = map_speakers(segments, live)
    if term_engine_factory is None:
        from terminology import TerminologyEngine

        term_engine_factory = TerminologyEngine
    terms = term_engine_factory()
    if translator_factory is None:
        from malbit_config import translation_engine
        from translate import build_translator

        def translator_factory():
            return build_translator(terms, translation_engine())
    translator = None
    deadline = clock() + TRANSLATE_BUDGET_SEC
    live_by_id = {row.get("id"): row for row in live if row.get("id")}
    rows = []
    for number, segment in enumerate(segments, 1):
        # Match the final caption spelling before the exact reuse check, even
        # after the budget for new translations has expired.
        segment["text"] = terms.apply_proper_noun_corrections(segment["text"], segment["lang"], log=False)
        translation = _live_translation(live_by_id.get(segment["utt_id"]), segment["text"], segment["lang"], terms)
        if not translation and clock() < deadline:
            if translator is None:
                translator = translator_factory()
            translation = _translate(translator, segment["text"], segment["lang"], deadline=deadline)
        rows.append({"schema": SCHEMA_VERSION, "n": number, **segment,
                     "translation": translation})
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (writer or _atomic_write)(session / FULL_TRANSCRIPT_NAME, text)
    return {"status": "complete", "segments": len(rows)}


# ---------------------------------------------------------------------------
# Consuming the result (minutes / open items)
# ---------------------------------------------------------------------------

def load_full_segments(session_dir, raw: bytes | None = None) -> list[dict] | None:
    """The validated segments, or None when the file is absent or unusable."""
    if raw is None:
        path = Path(session_dir) / FULL_TRANSCRIPT_NAME
        try:
            if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_FILE_BYTES:
                return None
            raw = path.read_bytes()
        except OSError:
            return None
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError:
        return None
    rows = []
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            return None
        if (not isinstance(row, dict) or row.get("schema") != SCHEMA_VERSION
                or not isinstance(row.get("text"), str) or not row["text"].strip()
                or not isinstance(row.get("start"), (int, float))
                or not isinstance(row.get("end"), (int, float))):
            return None
        rows.append(row)
    return rows or None


def _current(session_dir, raw: bytes | None = None, live_text: str | None = None):
    """Full segments with speakers re-mapped onto the CURRENT live labels
    (diarization may have relabelled utterances since the job ran)."""
    rows = load_full_segments(session_dir, raw)
    if rows is None:
        return None
    live = _live_rows(session_dir, live_text)
    if live:
        for row, new in zip(rows, map_speakers(rows, live)):
            row["speaker"] = new["speaker"] or row.get("speaker") or ""
            row["utt_id"] = new["utt_id"] or row.get("utt_id") or ""
    # Split turns share a speaker but need separate positions in the action timeline.
    counts = Counter(row.get("utt_id") for row in rows)
    for n, row in enumerate(rows, 1):
        if not row.get("utt_id") or counts[row["utt_id"]] > 1:
            row["utt_id"] = f"full_{n}"
    return rows


def _stamp(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def document_source_digest(raw: bytes, rendered_transcript: str) -> str:
    """Bind both the recovered bytes and the transcript after live speaker mapping."""
    digest = hashlib.sha256(raw)
    digest.update(b"\0")
    digest.update(rendered_transcript.encode("utf-8"))
    return digest.hexdigest()


def render_for_documents(
    session_dir, raw: bytes | None = None, live_text: str | None = None,
    *, require_korean_translation: bool = False,
):
    """(transcript_text, utterances_text, raw_bytes) in the live formats, or None."""
    if raw is None:
        path = Path(session_dir) / FULL_TRANSCRIPT_NAME
        try:
            raw = path.read_bytes() if path.is_file() and not path.is_symlink() else None
        except OSError:
            raw = None
    if raw is None:
        return None
    rows = _current(session_dir, raw, live_text)
    if rows is None:
        return None
    transcript, utterances = [], []
    for row in rows:
        speaker = row.get("speaker") or "Unknown"
        lang = row.get("lang") if row.get("lang") in ("ko", "en") else "en"
        transcript.append(f"[{_stamp(row['start'])}] {speaker} ({lang}): {row['text'].strip()}\n")
        translation = row.get("translation")
        if require_korean_translation and lang == "ko" and (
            not isinstance(translation, str) or not translation.strip(".…·⋯ ")
        ):
            # Let minutes use the established live transcript and its review
            # markers instead of inferring new facts from an untranslated row.
            return None
        if translation:
            transcript.append(f"  -> {translation}\n")
        utterances.append(json.dumps({
            "id": row["utt_id"], "channel": row.get("channel") or "mic",
            "asr_text": row["text"].strip(), "mt_text": row.get("translation") or "",
            "speaker": speaker, "lang": lang,
            "audio_start": row["start"], "audio_end": row["end"],
            "stt_avg_logprob": row.get("avg_logprob"),
            "stt_no_speech_prob": row.get("no_speech_prob"),
        }, ensure_ascii=False) + "\n")
    return "".join(transcript), "".join(utterances), raw


def open_item_lines(session_dir, raw: bytes | None = None, live_text: str | None = None):
    """Open-items Line dicts built from the full text, or None."""
    rows = _current(session_dir, raw, live_text)
    if rows is None:
        return None
    lines = []
    for row in rows:
        uid = row["utt_id"]
        lines.append({
            "n": len(lines) + 1, "uid": uid.removeprefix("utt_"), "utt_id": uid,
            "speaker": row.get("speaker") or "",
            "lang": row.get("lang") if row.get("lang") in ("ko", "en") else "",
            "text": row["text"].strip(), "translation": row.get("translation") or "",
        })
    return lines
