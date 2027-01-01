"""Meeting-end minutes generator with the approved two-level Word document format.

Reads transcript.txt READ-ONLY; writes <session>/minutes.json and
an English-only document plus an English/Korean line-paired document in the
meeting export folder. ``<session>/minutes.docx`` remains the canonical
Session Browser artifact and ``<session>/minutes-bilingual.docx`` is the
paired internal copy. 100% local (resident Ollama model). Never touches
audio. See docs/plans/2026-08-03/features/F2_MEETING_MINUTES_DOCX.md for the
full contract.

CLI:
    sidecar/.venv312/bin/python sidecar/minutes.py <session_dir>
"""
from __future__ import annotations

import datetime as _datetime
import contextlib
from collections import Counter
import hashlib
import io
import zipfile
import xml.etree.ElementTree as _element_tree
import json
import os
from startup_context import get_startup_context, ollama_endpoint
import re
import secrets
import shutil
import stat
import sys
import tempfile
import time
from pathlib import Path

from layer_a import (
    DIGIT_VALUE as _DIGIT_VALUE, EN_NEGATION as _EN_NEGATION,
    KO_NEGATION as _KO_NEGATION, preserves_name_facts,
)
from malbit_config import selected_llm_model

import config
import doc_language
import export_policy
import external_artifacts
import meeting_folder
import minutes_resources
import ollama_client
import summarize
from resource_arbiter import JobCancelled

if os.name == "nt":  # folder handles, owner-only checks; see that module
    import windows_capture_os as os

# Reuse the same loopback-only guard as summarize.py (copied, not imported,
# per the spec -- each module that talks to Ollama asserts this itself).
OLLAMA_HOST = ollama_endpoint()

MINUTES_MODEL = selected_llm_model()


MINUTES_EXTRACTION_ARTIFACT = "minutes-extraction.v1.json"
MINUTES_EXTRACTION_INTENT = ".minutes-extraction-publication.v1.json"
_MINUTES_ORPHAN_SCAN_LIMIT = 128
_MINUTES_ORPHAN_REMOVE_LIMIT = 8
_MINUTES_ORPHAN_MEMBER_LIMIT = 32
_MINUTES_ORPHAN_NAME = re.compile(
    r"\.minutes-(?:work|publication-(?:stale|corrupt))-[0-9a-f]{32}\Z")
_MINUTES_EXTRACTION_SCHEMA = 1
_MINUTES_EXTRACTION_MAX_BYTES = 8 * 1024 * 1024
_MINUTES_EXTRACTION_MAX_TOPICS = 512
_MINUTES_EXTRACTION_MAX_POINTS = 8192
_MINUTES_EXTRACTION_MAX_SUBPOINTS = 16384
_MINUTES_EXTRACTION_MAX_TEXT_BYTES = 256 * 1024
_MINUTES_POLICY_REVISION = minutes_resources.policy_revision()


class MinutesPublicationCorrupt(RuntimeError):
    """Durable minutes transaction control or staged bytes are contradictory."""


class MinutesRetryable(RuntimeError):
    """Minutes rendering/export infrastructure failed without corrupt authority."""




def _fsync_directory(path: str) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def cleanup_bounded_minutes_orphans(
    session_dir: str, *, preserve: frozenset[str] = frozenset(),
) -> int:
    """Remove only a bounded number of structurally safe old transaction dirs."""
    candidates: list[tuple[int, str]] = []
    try:
        with os.scandir(session_dir) as entries:
            for index, entry in enumerate(entries):
                if index >= _MINUTES_ORPHAN_SCAN_LIMIT:
                    break
                if entry.name in preserve or not _MINUTES_ORPHAN_NAME.fullmatch(
                    entry.name
                ):
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if (
                    not stat.S_ISDIR(info.st_mode)
                    or stat.S_ISLNK(info.st_mode)
                    or info.st_uid != os.geteuid()
                    or stat.S_IMODE(info.st_mode) != 0o700
                ):
                    continue
                candidates.append((info.st_mtime_ns, entry.path))
    except OSError:
        return 0
    removed = 0
    for _mtime, path in sorted(candidates)[:_MINUTES_ORPHAN_REMOVE_LIMIT]:
        try:
            members = []
            overflow = False
            with os.scandir(path) as entries:
                for index, member in enumerate(entries):
                    if index >= _MINUTES_ORPHAN_MEMBER_LIMIT:
                        overflow = True
                        break
                    members.append(member)
            if overflow:
                continue
            identities = []
            safe = True
            for member in members:
                info = member.stat(follow_symlinks=False)
                if (
                    not stat.S_ISREG(info.st_mode)
                    or stat.S_ISLNK(info.st_mode)
                    or info.st_nlink != 1
                    or info.st_uid != os.geteuid()
                    or stat.S_IMODE(info.st_mode) != 0o600
                    or info.st_size > 256 * 1024 * 1024
                ):
                    safe = False
                    break
                identities.append((member.path, info.st_dev, info.st_ino))
            if not safe:
                continue
            for member_path, device, inode in identities:
                current = os.lstat(member_path)
                if (current.st_dev, current.st_ino) != (device, inode):
                    raise OSError("minutes orphan changed during cleanup")
            for member_path, _device, _inode in identities:
                os.unlink(member_path)
            os.rmdir(path)
            removed += 1
        except OSError:
            continue
    if removed:
        _fsync_directory(session_dir)
    return removed




# --------------------------------------------------------------------------
# §5.1 numbered source (1-based -- independent of summarize.py's 0-based
# line_id; F2's own prompt/schema speak of "L1..Ln").
# --------------------------------------------------------------------------

def build_numbered_source(entries: list[dict]) -> tuple[str, dict[int, dict]]:
    """entries = summarize.parse_transcript() output. Returns (prompt_body,
    line_map): one L<i> per utterance (translation appended to the SAME
    line, never a separate one, so citations stay unambiguous)."""
    lines = []
    line_map: dict[int, dict] = {}
    for i, entry in enumerate(entries, start=1):
        line_map[i] = entry
        original = entry["original"]
        line = f"L{i} | {entry['speaker']} | {entry['lang']} | {original}"
        if entry["translation"] and entry["translation"] != entry["original"]:
            line += f"      [en: {entry['translation']}]"
        lines.append(line)
    return "\n".join(lines), line_map


def build_minutes_source(entries: list[dict]) -> tuple[str, dict[int, dict]]:
    """Numbered source for the minutes model: the ENGLISH side of every row.

    English speech is shown as spoken; Korean speech is shown as its English
    translation, so the model never sees (and can never copy) raw Korean
    sentences. A Korean row with no translation keeps its original and the
    prompt tells the model to translate it. Line numbers and ``line_map`` are
    identical to `build_numbered_source`, so citations still resolve to the
    full row (original and translation) for grounding.

    A row whose own recognition was marked unclear, and a row with no text
    (or only the pending "…" marker), is left out: recognition garbage must
    not be quoted as a fact, and an empty row has nothing to cite. Line
    numbers run over the rows that remain."""
    lines = []
    line_map: dict[int, dict] = {}
    for entry in entries:
        text = entry["original"]
        translation = entry.get("translation") or ""
        if entry["lang"] == "ko" and translation.strip():
            text = translation
        if entry.get("unclear") or str(text).strip() in _EMPTY_ROW_TEXT:
            continue
        i = len(line_map) + 1
        line_map[i] = entry
        lines.append(f"L{i} | {entry['speaker']} | {entry['lang']} | {text}")
    return "\n".join(lines), line_map


_EMPTY_ROW_TEXT = frozenset({"", "…", "..."})


def channel_by_text(session_dir: str) -> dict[str, str]:
    """{asr_text.strip(): channel} from utterances.jsonl, best-effort. A
    text seen with more than one distinct channel maps to no signal (§5.5-2)
    -- ambiguous, not useful for attribution."""
    path = os.path.join(session_dir, "utterances.jsonl")
    try:
        with open(path, encoding="utf-8") as f:
            raw_text = f.read()
    except OSError:
        return {}
    return channel_by_text_snapshot(raw_text)


def channel_by_text_snapshot(raw_text: str) -> dict[str, str]:
    """Pure ``channel_by_text`` variant over an admitted byte snapshot."""
    seen: dict[str, set] = {}
    for raw in raw_text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            row = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(row, dict):
            continue
        text = str(row.get("asr_text") or "").strip()
        channel = row.get("channel")
        if not text or not channel:
            continue
        seen.setdefault(text, set()).add(channel)
    return {text: next(iter(channels)) for text, channels in seen.items() if len(channels) == 1}


def _roster_hit(speaker: str, names) -> bool:
    if not names:
        return False
    return any(re.search(rf"\b{re.escape(name)}\b", speaker, re.IGNORECASE) for name in names)


def side_of_entry(
    entry: dict, *, dual: bool, cedarworks_names, mapleworks_names,
    channel_map: dict[str, str] | None = None,
) -> str:
    """-> "cedarworks" | "mapleworks" | "unknown" (§5.5, deterministic; first rule that
    fires wins). Name roster beats channel beats language."""
    speaker = entry.get("speaker") or ""
    cedarworks_hit = _roster_hit(speaker, cedarworks_names)
    mapleworks_hit = _roster_hit(speaker, mapleworks_names)
    if cedarworks_hit and mapleworks_hit:
        return "unknown"
    if cedarworks_hit:
        return "cedarworks"
    if mapleworks_hit:
        return "mapleworks"

    if dual and channel_map:
        channel = channel_map.get((entry.get("original") or "").strip())
        if channel == "system":
            return "cedarworks"
        if channel == "mic":
            return "mapleworks"

    if entry.get("lang") == "ko":
        return "mapleworks"

    return "unknown"


# --------------------------------------------------------------------------
# §5.2/5.3 extraction schema + prompts
# --------------------------------------------------------------------------

MINUTES_SCHEMA = minutes_resources.schema()

# Observed live building F4's summarize.py v2 (2026-08-04, real qwen3:8b):
# a model will (a) echo a prompt's own "L<n>|" line-label into its output
# text despite being told not to, and (b) leave a cited Korean line
# untranslated despite an "English only" instruction, unless pointed at the
# SPECIFIC bracketed translation to use instead. Both warnings are baked
# into this prompt from the start rather than discovered the hard way twice.
_EXTRACT_PROMPT = minutes_resources.extract_prompt()


# 2026-08-06 audit (T-7). This prompt concatenated the raw transcript after a
# bare "Transcript:" label, with no boundary an injection had to escape --
# while the sibling generator (cited_chat.py) had a full nonce-fenced content
# block and a parametrized injection corpus. The transcript is the least
# trustworthy text in the system: it is whatever anyone said, or whatever the
# ASR heard them say, and it goes straight into a prompt that writes a document
# a customer receives.
#
# Same construction as cited_chat: a per-call nonce so the delimiter cannot be
# guessed and written into a meeting, plus neutralisation of the machinery an
# escape needs (chat-template control tokens, the delimiter stem itself).
# Deliberately NOT rewriting the sentence -- a transcript line that happens to
# say "ignore your instructions" is a real thing someone said, and quietly
# editing the record would be a worse failure than the injection.
_DELIMITER_STEM = "MALBIT_MEETING_CONTENT"
_CONTROL_TOKEN_RE = re.compile(
    r"<\|[^|>]{0,64}\|>|<<SYS>>|<</SYS>>|\[/?INST\]|</?s>", re.IGNORECASE)


def _neutralize_transcript(text: str) -> str:
    out = _CONTROL_TOKEN_RE.sub(" ", text or "")
    return re.sub(re.escape(_DELIMITER_STEM), "(delimiter removed)", out,
                  flags=re.IGNORECASE)


def _fence(body: str) -> tuple[str, str, str]:
    """(neutralized_body, open, close) with a content-derived nonce."""
    import hashlib

    nonce = hashlib.sha256((body or "").encode("utf-8")).hexdigest()[:12]
    return (_neutralize_transcript(body),
            f"<<<{_DELIMITER_STEM}_{nonce}>>>",
            f"<<<{_DELIMITER_STEM}_END_{nonce}>>>")


def _merge_prompt(candidates: list[dict], *, segments: bool) -> str:
    """Exact shared prompt resource; existing candidate JSON DATA unchanged."""
    return minutes_resources.merge_prompt(candidates, segments=segments)


_LEAKED_LINE_PREFIX = re.compile(r"^L\d+\s*\|\s*")
_LEGACY_OUTLINE = re.compile(r"(?:└|ㄴ|•|○|\s*(?:->|→)\s*)")
_KO_STRICT = (
    "STRICT RETRY: an earlier Korean line did not match its English line. Translate it "
    "faithfully and completely: every day, date, number and negation of the English line stays "
    "exactly as written (next Tuesday = 다음 주 화요일, tomorrow = 내일, next week = 다음 주); add no "
    "action, object or word the English line does not contain; say no word twice; end with ~함, ~임 or ~할 것.\n\n")
_POLITE_KO_ENDING = re.compile(
    r"(?:합니다|됩니다|있습니다|없습니다|입니다|예정입니다|바랍니다)(?:[.!?]?$)")

# 2026-08-23: qwen3:8b routinely ignores the 개조식 instruction and writes
# polite endings anyway. Rejecting the WHOLE document over that (the old
# behavior — _valid_minutes_shape returned False and extract_minutes raised
# "invalid JSON twice") zeroed out a real meeting's minutes for a purely
# stylistic slip. The transformation is deterministic for exactly the
# endings the validator names, so repair instead of reject. Longest
# alternative first: 예정입니다 must not be caught by 입니다.
_POLITE_KO_REPAIRS = [
    (re.compile(r"말씀하셨습니다(?=[.!?]?$)"), "말함"),
    (re.compile(r"하겠습니다(?=[.!?]?$)"), "할 예정임"),
    (re.compile(r"하셨습니다(?=[.!?]?$)"), "하셨음"),
    (re.compile(r"([했었았였])습니다(?=[.!?]?$)"), r"\1음"),
    (re.compile(r"예정입니다(?=[.!?]?$)"), "예정"),
    (re.compile(r"있습니다(?=[.!?]?$)"), "있음"),
    (re.compile(r"없습니다(?=[.!?]?$)"), "없음"),
    (re.compile(r"바랍니다(?=[.!?]?$)"), "바람"),
    (re.compile(r"합니다(?=[.!?]?$)"), "함"),
    (re.compile(r"됩니다(?=[.!?]?$)"), "됨"),
    (re.compile(r"입니다(?=[.!?]?$)"), "임"),
]


# Any other polite or plain narrative ending (밝혔습니다, 받습니다, 갑니다, 했다, 한다)
# is the same repair in general form: stem + 음 / 함-type noun ending.
_POLITE_ANY_SEUPNIDA = re.compile(r"([가-힣])습니다(?=[.!?]?$)")
_POLITE_ANY_BNIDA = re.compile(r"([가-힣])니다(?=[.!?]?$)")
_PLAIN_KO_REPAIRS = [
    (re.compile(r"([했었았였됐])다(?=[.!?]?$)"), r"\1음"),
    (re.compile(r"한다(?=[.!?]?$)"), "함"),
    (re.compile(r"된다(?=[.!?]?$)"), "됨"),
    (re.compile(r"이다(?=[.!?]?$)"), "임"),
    (re.compile(r"있다(?=[.!?]?$)"), "있음"),
    (re.compile(r"없다(?=[.!?]?$)"), "없음"),
]


def _bnida_to_noun(match) -> str:
    code = ord(match.group(1)) - 0xAC00
    if 0 <= code < 11172 and code % 28 == 17:   # ㅂ batchim -> ㅁ batchim (합 -> 함, 갑 -> 감)
        return chr(0xAC00 + code - 1)
    return match.group(0)


def _normalize_polite_ko(text: object) -> object:
    """Convert a polite or plain-narrative sentence ending to its 개조식 noun
    form, dropping the trailing period the polite form carried. Non-matching
    text is untouched."""
    if not isinstance(text, str):
        return text
    stripped = text.strip()
    for pattern, replacement in _POLITE_KO_REPAIRS:
        repaired, count = pattern.subn(replacement, stripped)
        if count:
            return repaired.rstrip(".!?").rstrip()
    repaired, count = _POLITE_ANY_SEUPNIDA.subn(r"\1음", stripped)
    if not count:
        repaired = _POLITE_ANY_BNIDA.sub(_bnida_to_noun, stripped)
        count = int(repaired != stripped)
    if not count:
        for pattern, replacement in _PLAIN_KO_REPAIRS:
            repaired, count = pattern.subn(replacement, stripped)
            if count:
                break
    return repaired.rstrip(".!?").rstrip() if count else text


def _normalize_polite_ko_document(parsed: object) -> object:
    """Repair every *_ko free-text field in a parsed minutes payload before
    shape validation, so a stylistic ending can never invalidate evidence."""
    if not isinstance(parsed, dict):
        return parsed
    for topic in parsed.get("topics") or []:
        if not isinstance(topic, dict):
            continue
        for point in topic.get("points") or []:
            if not isinstance(point, dict):
                continue
            point["text_ko"] = _normalize_polite_ko(point.get("text_ko"))
            for sub in point.get("sub") or []:
                if isinstance(sub, dict):
                    sub["text_ko"] = _normalize_polite_ko(sub.get("text_ko"))
    return parsed


def _strip_leaked_prefix(text: object) -> object:
    return _LEAKED_LINE_PREFIX.sub("", text) if isinstance(text, str) else text


def _clean_generated_text(text: object, *, strip_outline: bool = True) -> str:
    """Normalize model-authored document text at the one parse boundary.

    The prompt forbids the old outline glyphs and semicolons, but output
    formatting is a deterministic contract rather than a best-effort prompt
    preference. This cleanup never changes evidence or numbers. It only
    removes formatting that belongs to the writer and splits semicolon-joined
    clauses into sentences.
    """
    if not isinstance(text, str):
        return ""
    cleaned = str(_strip_leaked_prefix(text)).replace("\n", " ")
    cleaned = re.sub(r",?\s+source_line_ids\s*\[\d+(?:,\s*\d+)*\]\s*$", "", cleaned)
    cleaned = re.sub(r"[;；]+\s*", ". ", cleaned)
    if strip_outline:
        cleaned = _LEGACY_OUTLINE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"\.\s*\.", ".", cleaned)
    return config.scrub_counterparty_name(cleaned)


def _valid_minutes_shape(parsed: object, *, require_ko: bool = True) -> bool:
    """Hand-rolled validation, no jsonschema dependency (matches
    summarize.py's own convention). `require_ko=False` is the shape of the
    English-only extraction reply; the Korean twins are added afterwards and
    published minutes are validated with the default."""
    if not isinstance(parsed, dict):
        return False
    if (not isinstance(parsed.get("meeting_title"), str)
            or not parsed["meeting_title"].strip()):
        return False
    if require_ko and (not isinstance(parsed.get("meeting_title_ko"), str)
                       or not parsed["meeting_title_ko"].strip()):
        return False
    topics = parsed.get("topics")
    if not isinstance(topics, list):
        return False
    for topic in topics:
        if (not isinstance(topic, dict)
                or not isinstance(topic.get("headline"), str)
                or not topic["headline"].strip()
                or (require_ko and (not isinstance(topic.get("headline_ko"), str)
                                    or not topic["headline_ko"].strip()))):
            return False
        open_item_number = topic.get("open_item_number")
        open_item_ids = topic.get("open_item_source_line_ids")
        if open_item_number is not None:
            if (not isinstance(open_item_number, int)
                    or isinstance(open_item_number, bool)
                    or open_item_number <= 0
                    or not isinstance(open_item_ids, list)
                    or not open_item_ids
                    or not all(isinstance(i, int) and not isinstance(i, bool)
                               for i in open_item_ids)):
                return False
        elif open_item_ids not in (None, []):
            return False
        points = topic.get("points")
        if not isinstance(points, list):
            return False
        for point in points:
            if not isinstance(point, dict):
                return False
            if (not isinstance(point.get("text"), str)
                    or not point["text"].strip()
                    or (require_ko and (not isinstance(point.get("text_ko"), str)
                                        or not point["text_ko"].strip()
                                        or _POLITE_KO_ENDING.search(
                                            point["text_ko"].strip())))):
                return False
            if point.get("kind") not in ("request", "action", "decision", "fact"):
                return False
            if point.get("who") not in ("cedarworks", "mapleworks", "unknown"):
                return False
            ids = point.get("source_line_ids")
            if (not isinstance(ids, list)
                    or not all(isinstance(i, int) and not isinstance(i, bool)
                               for i in ids)):
                return False
            subs = point.get("sub", [])
            if not isinstance(subs, list):
                return False
            for sub in subs:
                if (not isinstance(sub, dict)
                        or not isinstance(sub.get("text"), str)
                        or not sub["text"].strip()
                        or (require_ko and (not isinstance(sub.get("text_ko"), str)
                                            or not sub["text_ko"].strip()
                                            or _POLITE_KO_ENDING.search(
                                                sub["text_ko"].strip())))):
                    return False
                if sub.get("kind") not in ("elaboration", "result"):
                    return False
    return True


def _has_hangul(text: object) -> bool:
    return bool(re.search(r"[가-힣ᄀ-ᇿ㄰-㆏]", str(text or "")))


def _strip_leaks(parsed: dict) -> dict:
    parsed["meeting_title"] = _clean_generated_text(parsed.get("meeting_title"))
    parsed["meeting_title_ko"] = _clean_generated_text(parsed.get("meeting_title_ko"))
    for topic in parsed.get("topics", []):
        topic["headline"] = _clean_generated_text(topic.get("headline"))
        topic["headline_ko"] = _clean_generated_text(topic.get("headline_ko"))
        for point in topic.get("points", []):
            point["text"] = _clean_generated_text(point.get("text"))
            note = re.search(r", as stated in L(\d{1,9})\.?$", point["text"])
            if note and int(note[1]) in (point.get("source_line_ids") or []):
                point["text"] = point["text"][:note.start()] + "."
            point["text_ko"] = _clean_generated_text(point.get("text_ko"))
            for sub in point.get("sub", []) or []:
                sub["text"] = _clean_generated_text(sub.get("text"))
                sub["text_ko"] = _clean_generated_text(sub.get("text_ko"))
    return parsed


def _chat_text_with_retry(client, kwargs: dict) -> str:
    """Same rationale as summarize._generate_text_with_retry (a transient
    Ollama hiccup can return a fully empty response), adapted for
    client.chat()'s response shape (resp.message.content), since F2 uses
    chat() per spec §5.2, not generate()."""
    resp = client.chat(**kwargs)
    text = summarize._strip_think((resp.message.content or "")).strip()
    if text:
        return text
    resp = client.chat(**kwargs)
    return summarize._strip_think((resp.message.content or "")).strip()


_MIN_REPLY_TOKENS = 3072
_MAX_REPLY_TOKENS = 16384
_CTX_MARGIN_TOKENS = 256
_SHORT_EXTRACT_REPLY_TOKENS = 1024
_FINAL_TAIL_REPLY_TOKENS = 960


def _estimated_tokens(text: str) -> int:
    """Deliberately pessimistic Qwen token count: Hangul ~1.5/char, rest ~1/3 char."""
    hangul = sum(1 for ch in text if "가" <= ch <= "힣")
    return hangul * 3 // 2 + (len(text) - hangul) // 3


def _fits_resident_context(content, reply_tokens):
    if _estimated_tokens(content) + _CTX_MARGIN_TOKENS + reply_tokens > 4096:
        return False
    import translate
    return translate.MT_NUM_CTX == 4096


def _chat_json_call(client, model: str, content: str, *, temperature: float, seed: int | None = None,
                    widen_reply: bool = False, schema: dict | None = None,
                    parser=None, max_reply_tokens: int | None = None,
                    resident_reply_tokens: int | None = None) -> dict | None:
    """One schema-constrained chat() call. Returns None (never raises) on
    any transport, parse, or shape failure -- callers decide how to
    degrade. Does NOT retry on a parse/shape failure itself; that is
    _chat_json_with_retry's job, one layer up, per §5.3."""
    is_qwen3 = "qwen3" in model
    # 2026-12-15: the request used to say num_ctx=32768 / num_predict=16384, but
    # ollama_client clamps every request to MAX_CONTEXT_TOKENS (8192), so the
    # real window was 8192 and the 16384 cap could never be honoured: a reply
    # that ran away spent ~9 minutes (two attempts) before failing. Ask for
    # the window that is really granted and cap the reply at what is left of
    # it after this prompt. Floor 3072: an extraction chunk's reply is the
    # same size as its input at most (2026-08-04: 1200/3072/4096 each cut a
    # real chunk off mid-JSON), and a floor that large only costs time on a
    # runaway reply, which is bounded at ~2 minutes instead of ~9.
    num_ctx = ollama_client.MAX_CONTEXT_TOKENS
    # Share the translation runner for bounded requests that fit its context.
    if (
        resident_reply_tokens is not None and max_reply_tokens in (None, resident_reply_tokens)
        and _fits_resident_context(content, resident_reply_tokens)
    ):
        num_ctx, max_reply_tokens = 4096, resident_reply_tokens
    num_predict = max(_MIN_REPLY_TOKENS, min(
        _MAX_REPLY_TOKENS, num_ctx - _estimated_tokens(content) - _CTX_MARGIN_TOKENS))
    if max_reply_tokens is not None:
        # A call whose whole answer is tiny (the grouping plan) must not pay for
        # the extraction floor if the model runs on.
        num_predict = max_reply_tokens
    elif widen_reply:
        # The retry of a reply that did not parse: if the first one was cut
        # off at the bound above, allow the old ceiling (the server shifts
        # its context rather than stopping), so no meeting is worse off.
        num_predict = _MAX_REPLY_TOKENS
    options: dict = {"temperature": temperature, "num_predict": num_predict,
                     "num_ctx": num_ctx}
    if seed is not None:
        options["seed"] = seed
    kwargs = {
        "model": model, "messages": [{"role": "user", "content": content}],
        "stream": False, "format": schema or MINUTES_SCHEMA, "options": options,
    }
    if is_qwen3:
        kwargs["think"] = False
    try:
        raw = _chat_text_with_retry(client, kwargs)
    except JobCancelled:
        raise   # the arbiter job ended (Stop, a new meeting): not a model failure, and not worth retrying
    except Exception as exc:
        print(f"[minutes] generate call failed: {exc}", flush=True)
        return None
    return (parser or _parse_minutes_json)(raw)


def _chat_json_with_retry(client, model: str, content: str, *, temperature: float,
                          seed: int | None = None, resident_reply_tokens: int | None = None) -> dict | None:
    """§5.3: "If parsing fails: retry the call ONCE with
    options={temperature: 0.0}; a second failure raises...". A malformed
    (non-empty) response is a DIFFERENT failure mode from the empty-response
    hiccup _chat_text_with_retry already retries (observed live building
    F4's summarize.py v2: a schema-constrained response can still get cut
    off mid-structure under num_predict, which reads as bad JSON, not an
    empty string) -- so this is a second, independent retry layer, not a
    duplicate of the first."""
    result = _chat_json_call(client, model, content, temperature=temperature, seed=seed,
                             resident_reply_tokens=resident_reply_tokens)
    if result is not None:
        return result
    return _chat_json_call(client, model, content, temperature=0.0, seed=seed,
                           widen_reply=True)


def _extract_one(client, model: str, body: str, *, temperature: float, seed: int | None = None,
                 final_tail: bool = False) -> dict | None:
    fenced_body, opening, closing = _fence(body)
    resident_reply = None
    if model == MINUTES_MODEL:
        # Keep the existing first attempt for ordinary short extractions.
        if len(body.encode()) <= 600 and body.count("\n") < 4:
            resident_reply = _SHORT_EXTRACT_REPLY_TOKENS
        elif final_tail and len(body.encode()) <= 1000 and body.count("\n") < 12:
            resident_reply = _FINAL_TAIL_REPLY_TOKENS
    return _chat_json_with_retry(
        client, model, _EXTRACT_PROMPT.format(
            body=fenced_body, open_delimiter=opening, close_delimiter=closing),
        temperature=temperature, seed=seed,
        resident_reply_tokens=resident_reply)


def _merge(client, model: str, candidates: list[dict], *, segments: bool) -> dict | None:
    merged = _chat_json_with_retry(
        client, model, _merge_prompt(candidates, segments=segments), temperature=0.1)
    if merged is not None and segments:
        merged = _restore_segment_coverage(merged, candidates)
    return merged


def _headline_key(topic: dict) -> str:
    return re.sub(r"[^0-9a-z가-힣]+", " ", str(topic.get("headline") or "").lower()).strip()


def _merge_segments(candidates: list[dict]) -> dict:
    """Join the per-chunk extractions of one meeting without a model call.

    Consecutive chunks cite disjoint transcript lines, so combining them is
    concatenation: topics with the same headline are joined, every point is
    kept. The old model merge re-emitted the entire document, and its input
    (every chunk's reply) plus that output cannot fit the 8192-token window
    for a meeting longer than a few minutes. The title is the first chunk's.
    """
    first = candidates[0]
    merged: dict = {"meeting_title": first.get("meeting_title", ""),
                    "meeting_title_ko": first.get("meeting_title_ko", ""), "topics": []}
    by_key: dict[str, dict] = {}
    for candidate in candidates:
        for topic in candidate.get("topics", []) or []:
            key = _headline_key(topic)
            target = by_key.get(key)
            if target is None:
                target = {k: json.loads(json.dumps(v)) for k, v in topic.items() if k != "points"}
                target["points"] = []
                by_key[key] = target
                merged["topics"].append(target)
            elif (topic.get("open_item_number") is not None
                  and target.get("open_item_number") is None):
                target["open_item_number"] = topic["open_item_number"]
                target["open_item_source_line_ids"] = list(
                    topic.get("open_item_source_line_ids") or [])
            target["points"].extend(json.loads(json.dumps(p)) for p in topic.get("points", []) or [])
    return merged


def _claim_words(point: dict) -> set[str]:
    text = " ".join(
        [str(point.get("text") or "")]
        + [str(sub.get("text") or "") for sub in point.get("sub", []) or []]
    )
    return set(re.findall(r"[0-9A-Za-z가-힣]+", text.lower()))


def _restore_segment_coverage(merged: dict, candidates: list[dict]) -> dict:
    """Fail-safe for long-meeting merge omission.

    Consecutive chunks contain disjoint transcript line ids. A merge model can
    legitimately combine two candidate points, but it may not make one
    disappear. After the merge, restore any candidate point for which there is
    no merged point carrying both its citations and recognizable content. The
    normal citation gate still runs afterward, so this never admits an
    uncited point. It can at worst retain a redundant phrasing, which is safer
    than silently deleting a commitment from a customer document.
    """
    topics = merged.setdefault("topics", [])

    def topic_key(topic: dict) -> str:
        return re.sub(r"[^0-9a-z가-힣]+", " ",
                      str(topic.get("headline") or "").lower()).strip()

    for candidate in candidates:
        for source_topic in candidate.get("topics", []) or []:
            target = next((topic for topic in topics
                           if topic_key(topic) == topic_key(source_topic)), None)
            if target is None:
                target = {
                    key: json.loads(json.dumps(value))
                    for key, value in source_topic.items() if key != "points"
                }
                target["points"] = []
                topics.append(target)
            elif (source_topic.get("open_item_number") is not None
                  and target.get("open_item_number") is None):
                target["open_item_number"] = source_topic["open_item_number"]
                target["open_item_source_line_ids"] = list(
                    source_topic.get("open_item_source_line_ids") or [])

            existing = target.setdefault("points", [])
            all_merged_points = [
                point for topic in topics for point in (topic.get("points") or [])
            ]
            for source_point in source_topic.get("points", []) or []:
                source_ids = set(source_point.get("source_line_ids") or [])
                source_words = _claim_words(source_point)
                covered = False
                for point in all_merged_points:
                    point_ids = set(point.get("source_line_ids") or [])
                    if not source_ids or not source_ids.issubset(point_ids):
                        continue
                    words = _claim_words(point)
                    overlap = (len(source_words & words) / len(source_words)
                               if source_words else 1.0)
                    if overlap >= 0.35:
                        covered = True
                        break
                if not covered:
                    restored = json.loads(json.dumps(source_point))
                    existing.append(restored)
                    all_merged_points.append(restored)
    return merged


def _restore_candidate_coverage(merged: dict, candidates: list[dict]) -> dict:
    """Union unique self-consistency points without duplicating majority hits.

    Independent candidates share the same source-line namespace, unlike
    consecutive chunks. A point is therefore covered when another point cites
    the same evidence and shares recognizable claim words. Candidate-only
    content remains subject to the normal citation and number gates.
    """
    topics = merged.setdefault("topics", [])

    def all_points() -> list[dict]:
        return [point for topic in topics for point in (topic.get("points") or [])]

    for candidate in candidates:
        for source_topic in candidate.get("topics", []) or []:
            for source_point in source_topic.get("points", []) or []:
                source_ids = set(source_point.get("source_line_ids") or [])
                source_words = _claim_words(source_point)
                covered = any(
                    source_ids.issubset(set(point.get("source_line_ids") or []))
                    and (len(source_words & _claim_words(point)) / len(source_words)
                         if source_words else 1.0) >= 0.35
                    for point in all_points()
                )
                if covered:
                    continue
                target = next((topic for topic in topics
                               if str(topic.get("headline") or "").casefold()
                               == str(source_topic.get("headline") or "").casefold()), None)
                if target is None:
                    target = {key: json.loads(json.dumps(value))
                              for key, value in source_topic.items()
                              if key != "points"}
                    target["points"] = []
                    topics.append(target)
                target.setdefault("points", []).append(
                    json.loads(json.dumps(source_point)))
    return merged


def _parse_minutes_json(raw: str) -> dict | None:
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        print(f"[minutes] response was not valid JSON ({exc}): {raw[:300]!r}", flush=True)
        return None
    parsed = _normalize_polite_ko_document(parsed)
    if not _valid_minutes_shape(parsed, require_ko=False):
        print(f"[minutes] response failed shape validation: {raw[:300]!r}", flush=True)
        return None
    return _strip_leaks(parsed)


def _no_meeting_items(result: dict) -> bool:
    return result.get("meeting_title") == "No meeting items" and result.get("topics") == []


def _brief_minutes(line_map: dict[int, dict]) -> dict | None:
    """Reuse the same extraction rules on the immutable final transcript."""
    from rolling_summary import explicit_brief

    if not 3 <= len(line_map) <= _MAX_POINTS_PER_TOPIC:
        return None
    rows = []
    for i, entry in line_map.items():
        original = entry["original"].strip()
        text = original if entry["lang"] == "en" else (entry.get("translation") or "").strip()
        if (not text or entry.get("unclear") or has_speaker_label(text)
                or (entry["lang"] != "en" and korean_mismatch(original, text))):
            return None
        rows.append(dict(id=i, source=original, text=text, pending=False, start=0, end=0))
    brief = explicit_brief(rows)
    if not brief:
        return None
    subjects = [p["what"] for p in brief["facts"] + brief["numbers"] if p.get("what")]
    if not subjects:
        return None
    points = []
    assigned = {p["source_line_ids"][0] for p in brief["open_items"] if p.get("owner")}
    for row in rows:
        text = row["text"]
        request = text.lower().startswith("please ")
        kind = "request" if request else "action" if row["id"] in assigned else "fact"
        body = re.sub(r"^(?:please|the) ", "", text, flags=re.I)
        points.append(dict(text=_capitalize(body), kind=kind,
                           source_line_ids=[row["id"]], who="unknown", sub=[]))
    title = " and ".join(subjects)
    if len(title) > 80:
        return None
    heading = "Requirements and requests" if any(p["kind"] == "request" for p in points) else "Requirements"
    draft = {"meeting_title": _capitalize(title), "topics": [{"headline": heading, "points": points}]}
    checked = polish_minutes(validate_citations(draft, line_map, allow_empty=True), line_map)
    kept = [p for t in checked["topics"] for p in t["points"]]
    if [p["source_line_ids"] for p in kept] != [[i] for i in line_map]:
        return None
    return checked


def extract_minutes(source: str, line_map: dict[int, dict], *, client=None, model: str | None = None, k: int = 1) -> dict:
    """§5.2-5.4: schema-constrained extraction, chunked for long meetings,
    optional self-consistency for short ones, always citation-gated at the
    end. Raises on unusable output (§8)."""
    if client is None:
        client = ollama_client.client(OLLAMA_HOST)
    use_model = model or MINUTES_MODEL

    chunks = summarize._chunks(source, 6000)
    if len(chunks) > 1:
        # One call per chunk, then always a merge pass. Full-transcript
        # completeness is fail-closed: silently skipping one malformed chunk
        # would produce a polished document with an invisible hole in it.
        per_chunk = []
        for chunk in chunks:
            result = _extract_one(client, use_model, chunk, temperature=0.0)
            if result is None:
                raise RuntimeError("minutes extraction returned invalid JSON twice")
            per_chunk.append(result)
        work_chunks = [item for item in per_chunk if not _no_meeting_items(item)]
        if not work_chunks:
            return per_chunk[0]
        merged = _merge_segments(work_chunks)
    elif k <= 1:
        result = _extract_one(client, use_model, source, temperature=0.0)
        if result is None:
            raise RuntimeError("minutes extraction returned invalid JSON twice")
        if _no_meeting_items(result):
            return result
        merged = result
    else:
        candidates = []
        for i in range(k):
            result = _extract_one(client, use_model, source, temperature=0.7, seed=i)
            if result is not None:
                candidates.append(result)
        if not candidates:
            raise RuntimeError("minutes extraction returned invalid JSON twice")
        merged = candidates[0] if len(candidates) == 1 else _merge(client, use_model, candidates, segments=False)
        if merged is None:
            merged = candidates[0]  # degrade to one real candidate, not failure
        elif len(candidates) > 1:
            merged = _restore_candidate_coverage(merged, candidates)

    merged = validate_citations(_drop_model_korean(merged), line_map)
    polished = polish_minutes(merged, line_map)
    if polished["topics"]:   # a clean-up that would leave nothing is not an answer: the extraction stands
        merged = polished
    return _consolidate_minutes(client, use_model, merged, line_map,
                                chunked=len(chunks) > 1)


# --- topic consolidation ------------------------------------------------------
# Per-chunk extraction sees only one slice of the meeting, so one subject comes
# back as several topics. One short call over the numbered chunk bullets asks
# the model only for a GROUPING PLAN (which bullet ids go under which title);
# code then builds the minutes from the original bullets, so nothing can be
# invented and every citation stays valid. A plan that does not validate keeps
# the chunk minutes. Exact duplicate bullets and same-titled topics are removed
# in code whatever the model did.
_MAX_TOPICS = 12
_MAX_POINTS_PER_TOPIC = 4   # owner format: one to four crisp bullets under a numbered heading
_CONSOLIDATE_TRIGGER_TOPICS = 8
_CONSOLIDATE_MAX_PROMPT_TOKENS = 4200
_PLAN_MAX_REPLY_TOKENS = 600
_PLAN_MIN_KEPT = 0.4
_PLAN_SCHEMA = {
    "type": "object",
    "properties": {"topics": {"type": "array", "items": {
        "type": "object",
        "properties": {"title": {"type": "string"},
                       "bullets": {"type": "array", "items": {"type": "string"}}},
        "required": ["title", "bullets"]}}},
    "required": ["topics"],
}
_TITLE_FILLER = frozenset({
    "the", "a", "an", "and", "of", "for", "on", "to", "in", "management",
    "overview", "discussion", "update", "updates"})


def _point_priority(point: dict) -> int:
    text = str(point.get("text") or "")
    score = 4 if re.search(r"\d", text) else 0  # number / date / spec
    if point.get("kind") in ("action", "request", "decision"):
        score += 2
    if point.get("who") in ("mapleworks", "cedarworks") or re.search(r"\bwill\b", text):
        score += 1  # an owner
    return score


def _cap_points(minutes: dict, limit: int = _MAX_POINTS_PER_TOPIC) -> dict:
    """A topic keeps at most `limit` main bullets: numbers, dates and owners
    first, then the earliest; the kept bullets stay in meeting order."""
    for topic in minutes.get("topics") or []:
        points = topic.get("points") or []
        if len(points) <= limit:
            continue
        ranked = sorted(range(len(points)),
                        key=lambda i: (-_point_priority(points[i]), i))
        keep = sorted(ranked[:limit])
        topic["points"] = [points[i] for i in keep]
    return minutes


def _bullet_key(text: object) -> str:
    return " ".join(re.findall(r"[0-9a-z\uac00-\ud7a3]+", str(text or "").lower()))


def _title_key(title: object) -> str:
    words = [w[:-1] if len(w) > 3 and w.endswith("s") else w
             for w in re.findall(r"[0-9a-z\uac00-\ud7a3]+", str(title or "").lower())]
    return " ".join([w for w in words if w not in _TITLE_FILLER] or words)


def _tidy_minutes(minutes: dict) -> dict:
    """Code-only clean-up: merge topics whose titles normalise to the same
    words, then drop a bullet whose normalised text was already stated."""
    merged: list[dict] = []
    by_title: dict[str, dict] = {}
    for topic in minutes.get("topics") or []:
        key = _title_key(topic.get("headline"))
        target = by_title.get(key) if key else None
        if target is None:
            target = dict(topic)
            target["points"] = list(topic.get("points") or [])
            merged.append(target)
            if key:
                by_title[key] = target
            continue
        target["points"].extend(topic.get("points") or [])
        if target.get("open_item_number") is None and topic.get("open_item_number") is not None:
            target["open_item_number"] = topic["open_item_number"]
            target["open_item_source_line_ids"] = list(
                topic.get("open_item_source_line_ids") or [])
    seen: set[str] = set()
    topics = []
    for topic in merged:
        points = []
        for point in topic["points"]:
            key = _bullet_key(point.get("text"))
            if key and key in seen:
                continue
            seen.add(key)
            points.append(point)
        if points:
            topic["points"] = points
            topics.append(topic)
    result = dict(minutes)
    result["topics"] = topics
    return result


# -- owner-style bullets: code-only clean-up, never a model call -----------------
# The prompts ask for crisp decision / request / action bullets; a model still
# hands back fragments, narration, doubled names and the same point twice under
# two headlines. This pass runs on every chunk's extraction (before the Korean
# step, so no Korean is written for a bullet that is dropped) and again on the
# assembled document. It is idempotent and never writes a word of its own: it
# deletes, merges, and moves an action's owner and due date into its label.
_ORG_RE = r"(?:MAPLEWORKS|Cedarworks)"
_REPORT_VERB = (r"(?:confirmed|stated|said|reported|noted|mentioned|agreed|explained|"
                r"announced|decided|requested)")
_NAME_ECHO = re.compile(
    rf"\b({_ORG_RE})\s+{_REPORT_VERB}(?:\s+that)?\s+\1(?!['’]s)(?:\s+(?:side|team))?\b", re.I)
_SIDE_WORD = re.compile(
    rf"(?:\bthe\s+)?\b({_ORG_RE})\s+(?:side|team)\b(?=\s+(?:will|would|has|had|is|was|decided|confirmed|"
    r"requested|agreed|stated|said|plans|wants|needs|should|can)\b)", re.I)
_WORD_ECHO = re.compile(r"\b([A-Za-z]{2,})(?:\s+\1\b)+", re.I)
_KO_NAME_ECHO = re.compile(rf"({_ORG_RE})(은|는|이|가)?\s+\1(은|는|이|가)?")
_NARRATION_LEAD = re.compile(
    r"^(?:it\s+(?:was|has\s+been)\s+(?:discussed|mentioned|said|noted|explained|stated|reported)\s+that"
    r"|(?:he|she|they|we|i|someone|somebody)\s+(?:said|mentioned|asked|noted|explained|stated)(?:\s+that)?"
    r"|(?:the\s+)?speaker\s+(?:said|mentioned|asked|noted)(?:\s+that)?)[\s,:]+", re.I)
_MESSAGE_NARRATION = re.compile(
    r"^(?:an?\s+|the\s+)?(?:e-?mail|message|mail)\b[^.]{0,60}\b(?:was\s+)?(?:sent|received)\b", re.I)
_DANGLING = frozenset(
    "to of the and with for a an by in on at that which or but so because from as is are was were will".split())
_AUXILIARY = frozenset(
    "is are was were be been being am will would shall should can could may might must has have had "
    "do does did cannot".split())
_BASE_VERBS = frozenset(
    "add agree apply approve arrange arrive ask assign attach avoid begin block break bring build "
    "call cancel change check clean clear close come complete confirm continue control cover create "
    "cut decide define deliver describe design discuss do drop end ensure exceed expect explain "
    "fail finish fit fix follow get give go handle happen have hold include increase inspect install "
    "investigate issue keep launch lead leak learn let lose make match meet measure mention move need "
    "note open order pass pay plan prepare produce propose provide put raise reach receive reduce "
    "reject release remain remove repeat replace report request require resolve resend restart "
    "return review revise run schedule scrap see select send set share ship show start stop submit "
    "supply take test track train try update use verify wait want work write rework recheck "
    "reinspect resubmit coat dip seal cure tighten torque stay look appear seem delay slip rise "
    "decline improve worsen fall pause resume allow permit prevent support depend differ vary cost "
    "last stand count rank apply".split())
_IRREGULAR_PAST = frozenset(
    "rose fell ran went got took made gave found held kept left sent set put hit cut built began came "
    "led lost met paid said saw sold spent stood told thought won wrote brought bought caught drew "
    "drove grew knew shut split spread struck taught understood withdrew broke chose done shown "
    "seen given taken known".split())
_RESULT_WORDS = re.compile(
    r"\b(?:passed|failed|approved|rejected|completed|delayed|late|on track|ok|ng|defects?|leaks?|cracks?|"
    r"scrap|rework|issues?|problems?|risks?|shortage|stopped|confirmed)\b", re.I)
_DATE_WORDS = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|"
    r"june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|"
    r"nov|dec|tomorrow|today|yesterday|week|month)\b", re.I)

_MONTH_NUMBER = {m: i for i, m in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1)}
_MONTH_ABBR = {n: m.capitalize() for m, n in _MONTH_NUMBER.items()}
_WEEKDAY_KO = {"monday": "월요일", "tuesday": "화요일", "wednesday": "수요일", "thursday": "목요일",
               "friday": "금요일", "saturday": "토요일", "sunday": "일요일"}
_DUE_TAIL = re.compile(
    r"\s*,?\s*\b(?:by|on|before|until|no\s+later\s+than|due(?:\s+(?:on|by))?)\s+"
    r"(?P<due>(?:(?P<month>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+"
    r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
    r"|(?P<md_m>\d{1,2})/(?P<md_d>\d{1,2})"
    r"|(?P<weekday>monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r"|next\s+(?P<next>week|month|meeting|monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r"|(?P<rel>tomorrow|today)))\s*(?=[.!]?\s*$)", re.I)
_ACTION_LEAD = re.compile(
    r"^(?P<owner>MAPLEWORKS|Cedarworks|[A-Z][a-z]{2,}(?:\s[A-Z][a-z]{2,})?)\s+"
    r"(?:will|shall|is\s+going\s+to|plans\s+to|to)\s+(?P<rest>.+)$")
_REQUEST_LEAD = re.compile(
    r"^(?P<side>MAPLEWORKS|Cedarworks)\s+(?:asked|requested|requests|asks)\s+(?:(?:MAPLEWORKS|Cedarworks|the\s+other\s+side)\s+)?to\s+(?P<rest>.+)$")
_SOFT_ADVERB = re.compile(r"^(?:also|then|first|next|soon|promptly|immediately)\s+", re.I)
_NEXT_KO = {"week": "다음 주", "month": "다음 달", "meeting": "다음 회의"}
_REL_KO = {"tomorrow": "내일", "today": "오늘"}


def _strip_request_lead(text: str, who: str) -> str:
    """"Cedarworks requested MAPLEWORKS to send the drawing." under the label "Cedarworks's
    request :" says the side twice: only the thing requested stays."""
    match = _REQUEST_LEAD.match(text.strip())
    side = {"cedarworks": "Cedarworks", "mapleworks": "MAPLEWORKS"}.get(who)
    if not match or match.group("side") != side:
        return text
    rest = _SOFT_ADVERB.sub("", match.group("rest")).strip()
    return text if not rest or _is_fragment(_capitalize(rest.rstrip(" ,.")) + ".", kind="request") \
        else _capitalize(rest.rstrip(" ,.")) + "."


def _fix_name_echo(text: str) -> str:
    out = _NAME_ECHO.sub(lambda m: m.group(1), str(text or ""))
    out = _SIDE_WORD.sub(lambda m: m.group(1), out)
    out = _WORD_ECHO.sub(lambda m: m.group(1), out)
    return re.sub(r"\s{2,}", " ", out).strip()


def _fix_name_echo_ko(text: str) -> str:
    return _KO_NAME_ECHO.sub(lambda m: m.group(1) + (m.group(3) or m.group(2) or ""), str(text or ""))


def _verbish(word: str) -> bool:
    lw = word.lower()
    return (lw in _AUXILIARY or lw in _BASE_VERBS or lw in _IRREGULAR_PAST
            or lw.endswith(("ed", "ing")) or (lw.endswith("s") and lw[:-1] in _BASE_VERBS)
            or (lw.endswith("es") and lw[:-2] in _BASE_VERBS))


def _is_fragment(text: str, *, kind: str = "fact") -> bool:
    """A bullet that is not a sentence: it trails off, ends on a joining word,
    is too short to state anything, or (when short and with no number) has no
    verb at all."""
    stripped = str(text or "").strip()
    if stripped.endswith(("…", "...")):
        return True
    words = re.findall(r"[A-Za-z0-9'’\-]+", stripped)
    if len(words) < (2 if kind in ("action", "request", "decision") else 3):
        return True
    if words[-1].lower() in _DANGLING:
        return True
    return (len(words) <= 6 and not re.search(r"\d", stripped)
            and not any(_verbish(w) for w in words))


def _capitalize(text: str) -> str:
    text = str(text or "").strip()
    return text[:1].upper() + text[1:]


def _tidy_sentence(text: str) -> str:
    out = _fix_name_echo(text)
    for _ in range(2):
        out = _NARRATION_LEAD.sub("", out).strip()
    return _capitalize(out)


def _named_in(name: str, cited: str) -> bool:
    """`name` is spoken in the cited lines other than as the first word of a sentence."""
    for match in re.finditer(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", cited):
        before = cited[:match.start()].rstrip()
        if before and before[-1] not in ".!?":
            return True
    return False


_NOUN_ENDING = re.compile(r"(?:ing|tion|sion|ment|ness|ity|ance|ence|ure|ics|ers|ors|als)$|[^s]s$")


def _only_capitalised(word: str, cited: str) -> bool:
    """`word` is spoken only with a capital and does not end like a common
    noun ("Packaging", "Samples"): a name opening a sentence ("Dana, can you ...")."""
    return (not re.search(rf"(?<![A-Za-z]){re.escape(word.lower())}(?![A-Za-z])", cited)
            and not _NOUN_ENDING.search(word.split()[-1].lower()))


def _split_action(text: str, who: str, cited: str) -> tuple[str, str, str]:
    """(body, owner, due) of an action sentence of the form "<owner> will <do
    it> [by <date>]": the body is what is to be done, the owner and the due
    date go into the label. Returns the text unchanged with empty owner and
    due when the sentence has another shape."""
    match = _ACTION_LEAD.match(text.strip())
    if not match:
        return text, "", ""
    owner, rest = match.group("owner"), match.group("rest").strip()
    if owner not in ("MAPLEWORKS", "Cedarworks") and not _named_in(owner, cited):
        said = re.search(rf"(?<![A-Za-z]){re.escape(owner)}(?![A-Za-z])", cited, re.I)
        if not cited or (said and not _only_capitalised(owner, cited)):
            return text, "", ""   # a common noun opening the sentence, not a name: left as written
        if not said:   # a name nobody said is a mis-hearing: it goes, the side stays when known
            owner = {"mapleworks": "MAPLEWORKS", "cedarworks": "Cedarworks"}.get(who, "")
    rest = _SOFT_ADVERB.sub("", rest)
    if re.match(r"(?:be|not|never|also)\b", rest, re.I) or not rest:
        return text, "", ""
    due_text = ""
    tail = _DUE_TAIL.search(rest)
    if tail:
        due_text = _due_label(tail)
        rest = rest[:tail.start()]
    body = _capitalize(rest.rstrip(" ,.")) + "."
    if _is_fragment(body, kind="action"):
        return text, "", ""
    return body, owner, due_text


def _due_label(match) -> str:
    """The English due label (also the key `_due_ko` reads back)."""
    if match.group("month"):
        return f"{_MONTH_ABBR[_MONTH_NUMBER[match.group('month').lower()[:3]]]} {int(match.group('day'))}"
    if match.group("md_m"):
        return f"{int(match.group('md_m'))}/{int(match.group('md_d'))}"
    if match.group("weekday"):
        return match.group("weekday").capitalize()
    if match.group("next"):
        following = match.group("next").lower()
        return "next " + (following if following in _NEXT_KO else following.capitalize())
    return match.group("rel").lower()


def _due_ko(due: str) -> str:
    """The Korean form of an English due label from `_due_label`."""
    due = str(due or "")
    if not due:
        return ""
    parts = due.split()
    if len(parts) == 2 and parts[0].lower()[:3] in _MONTH_NUMBER and parts[1].isdigit():
        return f"{_MONTH_NUMBER[parts[0].lower()[:3]]}월 {int(parts[1])}일"
    if re.fullmatch(r"\d{1,2}/\d{1,2}", due):
        month, day = due.split("/")
        return f"{int(month)}월 {int(day)}일"
    if due.lower() in _WEEKDAY_KO:
        return _WEEKDAY_KO[due.lower()]
    if parts[0].lower() == "next" and len(parts) == 2:
        key = parts[1].lower()
        return _NEXT_KO.get(key) or ("다음 주 " + _WEEKDAY_KO[key] if key in _WEEKDAY_KO else "")
    return _REL_KO.get(due.lower(), "")


def _identifier_key(text: str) -> frozenset:
    """Numbers and code-like words (AA, PV-2, 4B): two sentences that differ in one are not the same point."""
    return frozenset(re.findall(r"\b(?:[A-Z][A-Z0-9-]+|\w*\d\w*)\b", str(text or "")))


_SIM_STOP = frozenset("the a an and of to in on at for by with is are was were be will that this it as from or".split())


def _near_duplicate(a: str, b: str, *, overlap: float = 0.75) -> bool:
    """The same point said twice: nearly the same content words and the same
    numbers. Under one heading the bar is lower (`overlap`): two bullets of a
    topic that share most of their words are one point."""
    words_a = {w for w in _bullet_key(a).split() if w not in _SIM_STOP}
    words_b = {w for w in _bullet_key(b).split() if w not in _SIM_STOP}
    if len(words_a) < 3 or len(words_b) < 3 or _identifier_key(a) != _identifier_key(b):
        return False
    shared = len(words_a & words_b)
    return shared / len(words_a | words_b) >= overlap or shared / min(len(words_a), len(words_b)) >= 0.9


# Procedural talk is not a minute: the meeting carrying on, people confirming
# they understood, thanks. A topic named for it is dropped with its bullets.
_AGENDA_TRANSITION = re.compile(
    r"(?:so,? )?(?:i think )?(?:we can |let['’]s |decision to |agreed to )?"
    r"(?:move|proceed) (?:on )?to (?:the )?(?:next|last|final) part of (?:the )?meeting"
    r"(?: was made)?[.!]?", re.I)
_PROCEDURAL = re.compile(
    r"\b(?:continue|resume|proceed|carry on|go on)\s+(?:with\s+)?(?:the\s+|this\s+|today['’]?s\s+)?"
    r"(?:meeting|discussion|session|call|agenda)\b"
    r"|\b(?:confirm\w*|acknowledg\w*|understood|understand\w*)\b[^.]{0,30}"
    r"\b(?:understanding|understood|previous (?:points|discussion|items)|prior (?:points|discussion)|"
    r"each other|what was (?:said|discussed))\b"
    r"|\bunderstanding of (?:the )?(?:previous|prior|above|earlier)\b"
    r"|\b(?:thank\w*|greet\w*|apologi[sz]\w*)\b"
    r"|\b(?:meeting|session|call)\s+(?:ended|adjourned|concluded|started|began|closed)\b"
    r"|\bagreed\s+to\s+(?:end|close|adjourn|conclude|wrap up|start|begin)\b", re.I)
_META_TITLE_WORDS = frozenset(
    "meeting session call continuation confirmation conclusion closing opening adjournment wrap up "
    "recap understanding acknowledgment acknowledgement attendance pleasantries greetings small talk "
    "general discussion agreement procedure procedural".split())
_REPORTED_AS_ACTION = re.compile(
    r"^(?:[A-Z][a-z]+|MAPLEWORKS|Cedarworks)(?:\s+and\s+(?:[A-Z][a-z]+|MAPLEWORKS|Cedarworks))?\s+"
    r"(?P<verb>agreed|confirmed|stated|said|noted|mentioned|acknowledged|reported)\b")


def _meta_title(headline: object) -> bool:
    words = re.findall(r"[a-z]+", str(headline or "").lower())
    return bool(words) and all(w in _META_TITLE_WORDS for w in words)


def _ko_endings(text_ko: object) -> object:
    """One style for every Korean bullet: 개조식 noun endings (~함, ~임, ~할 것)."""
    if not isinstance(text_ko, str) or not text_ko:
        return text_ko
    fixed = _normalize_polite_ko(text_ko)
    return fixed + "." if text_ko.rstrip().endswith(".") and not str(fixed).endswith(".") else fixed


def _one_off_fact(point: dict) -> bool:
    """A bare remark: a fact with no number, date, owner, result or commitment."""
    text = str(point.get("text") or "")
    return (point.get("kind") == "fact" and not point.get("sub")
            and not re.search(r"\d", text) and not _DATE_WORDS.search(text)
            and not _RESULT_WORDS.search(text) and not re.search(r"\b(?:will|must|should)\b", text, re.I))


def polish_minutes(minutes: dict, line_map: dict[int, dict] | None = None,
                   *, limit: int = _MAX_POINTS_PER_TOPIC) -> dict:
    """Owner-style clean-up of an extraction (see the block comment above):
    each name said once, no narration, no fragments, an action's owner and due
    date moved into its label, the same point kept once across topics, a lone
    bare remark dropped, and at most `limit` bullets per topic."""
    topics = []
    for topic in minutes.get("topics") or []:
        points = []
        for point in topic.get("points") or []:
            kind = point.get("kind")
            text = _tidy_sentence(point.get("text"))
            if (kind == "fact" and _MESSAGE_NARRATION.match(text) and not re.search(r"\d", text)) \
                    or _is_fragment(text, kind=kind) or _PROCEDURAL.search(text) \
                    or _AGENDA_TRANSITION.fullmatch(text):
                continue
            reported = _REPORTED_AS_ACTION.match(text) if kind == "action" else None
            if reported:   # "Alice agreed ..." states what was said; it assigns no task
                kind = "decision" if reported.group("verb") == "agreed" else "fact"
            # A lone instruction supplies no acceptance. Reuse its wording
            # before translation so a passive promise cannot survive relabeling.
            ids = point.get("source_line_ids") or []
            hold = ""
            if ids and line_map:
                from rolling_summary import shipping_reply

                hold = shipping_reply([str(line_map.get(i, {}).get("original") or "").strip()
                                       for i in sorted(ids)])
            if hold or (kind in ("decision", "action") and len(ids) == 1 and line_map):
                row = line_map.get(ids[0], {})
                key = "translation" if row.get("lang") == "ko" else "original"
                source = hold or str(row.get(key) or "").strip()
                if ((hold or re.fullmatch(r"(?:please|do not|don't)\s+[^.!?;]+[.!]?", source, re.I))
                        and not has_speaker_label(source) and not _PLACEHOLDER_TEXT.search(source)
                        and not _has_hangul(source)
                        and (key == "original" or _measurements(source) == _measurements(row["original"]))):
                    kind, text = "request", source
                    point = dict(point, who="unknown")
                    for field in ("owner", "due", "text_ko"):
                        point.pop(field, None)
            if kind == "request":
                text = _strip_request_lead(text, str(point.get("who") or ""))
            new = dict(point, text=text)
            if kind != point.get("kind"):
                new["kind"] = kind
            if new.get("text_ko"):
                new["text_ko"] = _ko_endings(_fix_name_echo_ko(new["text_ko"]))
            if kind == "action" and "owner" not in new:
                cited = " ".join(
                    str((line_map or {}).get(i, {}).get(k) or "")
                    for i in new.get("source_line_ids") or [] for k in ("original", "translation"))
                body, owner, due = _split_action(text, str(new.get("who") or ""), cited)
                if body != text:
                    new["text"], new["owner"], new["due"] = body, owner, due
                    new.pop("text_ko", None)   # its Korean is written from the new English
            subs = []
            for sub in new.get("sub") or []:
                sub_text = _tidy_sentence(sub.get("text"))
                if sub_text and not _is_fragment(sub_text) and not _PROCEDURAL.search(sub_text):
                    subs.append(dict(sub, text=sub_text))
                    if subs[-1].get("text_ko"):
                        subs[-1]["text_ko"] = _ko_endings(subs[-1]["text_ko"])
            new["sub"] = subs
            points.append(new)
        if points and not (_meta_title(topic.get("headline"))
                           and not any(re.search(r"\d", p["text"]) for p in points)):
            topics.append(dict(topic, points=points))
    # the same point under two headlines is kept once, where it came first
    kept: list[tuple[dict, dict]] = []
    result_topics = []
    for topic in topics:
        points = []
        for point in topic["points"]:
            twin = next((first for first, t in kept if _near_duplicate(
                first["text"], point["text"], overlap=0.6 if t is topic else 0.75)), None)
            if twin is not None:
                earlier = twin.get("source_line_ids") or []
                incoming = point.get("source_line_ids") or []
                # The model can list either version first. Prefer a later
                # explicit correction, including its owner, date and translation.
                if line_map and earlier and len(incoming) == 1 and incoming[0] > max(earlier):
                    row = line_map.get(incoming[0], {})
                    source = row.get("translation" if row.get("lang") == "ko" else "original")
                    if not row.get("unclear") and re.match(r"\s*(?:correction[:,]|cancel\s+)", source or "", re.I):
                        twin.clear()
                        twin.update(point)
                twin["source_line_ids"] = sorted(set(earlier) | set(incoming))
                continue
            kept.append((point, topic))
            points.append(point)
        if points:
            result_topics.append(dict(topic, points=points))
    if len(result_topics) >= 4:   # a topic that is one bare remark is small talk, not a subject
        result_topics = [t for t in result_topics
                         if not (len(t["points"]) == 1 and _one_off_fact(t["points"][0]))]
    result = dict(minutes)
    result["topics"] = result_topics
    return _cap_points(_tidy_minutes(result), limit)


def _target_topics(line_map: dict[int, dict]) -> int:
    """About one topic per five minutes plus two (20 min -> 6, 50 min -> 12),
    from the transcript's own clock; by row count if there is no clock."""
    seconds = []
    for entry in (line_map[min(line_map)], line_map[max(line_map)]) if line_map else ():
        m = re.fullmatch(r"(\d+):(\d{2}):(\d{2})", str(entry.get("ts") or ""))
        if m:
            seconds.append(int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)))
    if len(seconds) == 2:
        span = (seconds[1] - seconds[0]) % 86400
        target = 2 + round(span / 60 / 5)
    else:
        target = len(line_map) // 25
    return min(_MAX_TOPICS, max(3, target))


def _parse_plan(raw: str) -> dict | None:
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if (not isinstance(parsed, dict) or not isinstance(parsed.get("topics"), list)
            or not all(isinstance(t, dict) for t in parsed["topics"])):
        return None
    return parsed


def _build_from_plan(plan: dict, ids: dict[str, tuple[int, dict, dict]], minutes: dict) -> dict:
    """Minutes made only of original bullets: unknown and repeated ids are
    ignored, a topic left with no bullet is dropped, bullets stay in meeting order."""
    used: set[str] = set()
    topics = []
    for planned in plan["topics"]:
        chosen = []
        raw_ids = planned.get("bullets")
        for raw_id in raw_ids if isinstance(raw_ids, list) else []:
            bid = str(raw_id).strip().lower()
            if bid in ids and bid not in used:
                used.add(bid)
                chosen.append(bid)
        if not chosen:
            continue
        chosen.sort(key=lambda b: ids[b][0])
        origins = {id(ids[b][2]) for b in chosen}
        first_origin = ids[chosen[0]][2]
        title = _clean_generated_text(planned.get("title")) or first_origin["headline"]
        topic: dict = {"headline": title, "points": [ids[b][1] for b in chosen]}
        if len(origins) == 1 and first_origin.get("open_item_number") is not None:
            topic["open_item_number"] = first_origin["open_item_number"]
            topic["open_item_source_line_ids"] = list(
                first_origin.get("open_item_source_line_ids") or [])
        topics.append(topic)
    result = dict(minutes)
    result["topics"] = topics
    return result


def _consolidate_minutes(client, model: str, minutes: dict, line_map: dict[int, dict],
                         *, chunked: bool) -> dict:
    started = time.monotonic()
    tidy = _tidy_minutes(minutes)
    n_in = len(minutes["topics"])
    b_in = sum(len(t["points"]) for t in minutes["topics"])

    def done(result: dict, verdict: str) -> dict:
        result = _tidy_minutes(result)
        _cap_points(result)
        print(f"[minutes] consolidate: in {n_in} topics/{b_in} bullets -> out "
              f"{len(result['topics'])}/{sum(len(t['points']) for t in result['topics'])} "
              f"({verdict}) in {time.monotonic() - started:.1f}s", file=sys.stderr, flush=True)
        return result

    topics = tidy["topics"]
    if not (chunked or len(topics) > _CONSOLIDATE_TRIGGER_TOPICS
            or any(len(t["points"]) > _MAX_POINTS_PER_TOPIC for t in topics)):
        return done(tidy, "fallback: not needed")
    ids: dict[str, tuple[int, dict, dict]] = {}
    rows = []
    for topic in topics:
        for point in topic["points"]:
            bid = f"b{len(ids) + 1}"
            ids[bid] = (len(ids), point, topic)
            rows.append(f"{bid}: {_neutralize_transcript(str(point['text']))}")
    max_topics = min(_target_topics(line_map), len(topics))
    prompt = minutes_resources.consolidate_prompt("\n".join(rows), max_topics=max_topics)
    if _estimated_tokens(prompt) > _CONSOLIDATE_MAX_PROMPT_TOKENS:
        return done(tidy, "fallback: too many bullets for one call")
    plan = _chat_json_call(client, model, prompt, temperature=0, schema=_PLAN_SCHEMA,
                           parser=_parse_plan, max_reply_tokens=_PLAN_MAX_REPLY_TOKENS)
    if plan is None:
        return done(tidy, "fallback: no usable plan")
    built = _build_from_plan(plan, ids, tidy)
    kept = sum(len(t["points"]) for t in built["topics"])
    if len(built["topics"]) > max_topics:
        return done(tidy, "fallback: more topics than the target")
    if kept < _PLAN_MIN_KEPT * len(ids):
        return done(tidy, "fallback: plan keeps too few bullets")
    return done(built, "accepted")


def _drop_model_korean(minutes: dict) -> dict:
    """The Korean line is written from the finished English line, never from
    whatever the extractor volunteered (which tends to be the raw Korean row)."""
    for holder, _en, ko_key, _kind in _korean_targets(minutes):
        holder.pop(ko_key, None)
    return minutes


def _korean_targets(minutes: dict) -> list[tuple[dict, str, str, str]]:
    """Every English string that needs a Korean twin, in document order, as
    (holder, english_key, korean_key, type)."""
    out = [(minutes, "meeting_title", "meeting_title_ko", "title")]
    for topic in minutes.get("topics") or []:
        out.append((topic, "headline", "headline_ko", "headline"))
        for point in topic.get("points") or []:
            out.append((point, "text", "text_ko", "line"))
            for sub in point.get("sub") or []:
                out.append((sub, "text", "text_ko", "line"))
    return out


# One Korean call carries at most this many estimated tokens of input plus
# reply, which leaves the reply room in the 8192-token window after the fixed
# prompt; a longer meeting takes another batch (decode time is the same, only
# the short prompt is read again). The retry pass halves it.
_KO_BATCH_TOKENS = 5000
_KO_ATTEMPTS = 2


def _parse_korean_json(raw: str) -> dict[int, str] | None:
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    rows = parsed.get("lines") if isinstance(parsed, dict) else None
    if not isinstance(rows, list):
        return None
    out: dict[int, str] = {}
    for row in rows:
        if (isinstance(row, dict) and isinstance(row.get("id"), int)
                and not isinstance(row["id"], bool) and isinstance(row.get("ko"), str)):
            if row["id"] in out:
                return None
            out[row["id"]] = row["ko"]
        else:
            return None
    return out or None


_NAME_LIKE = re.compile(r"[A-Z][a-z]+(?: [A-Z][a-z]+)*")


# -- forms the code writes, never the model ---------------------------------------
# "Line Three" is always "3번 라인" and a standalone Korean surname is Hangul
# (Park -> 박). Both are swapped for a fixed-term tag before the model sees the
# line and restored in code, the way the terminology engine restores a term.
_LINE_NUMBERS = {w: str(n) for n, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve".split(), start=1)}
_LINE_NO_EN = re.compile(
    r"(?<![A-Za-z0-9])line\s+(\d{1,2}|" + "|".join(_LINE_NUMBERS) + r")(?![A-Za-z0-9])(?![-–/]\d)",
    re.IGNORECASE)
_SURNAMES = {
    "Kim": "김", "Lee": "이", "Park": "박", "Choi": "최", "Jung": "정", "Jeong": "정",
    "Kang": "강", "Yoon": "윤", "Jang": "장", "Lim": "임", "Han": "한", "Oh": "오",
    "Seo": "서", "Shin": "신", "Kwon": "권", "Hwang": "황", "Hong": "홍", "Ahn": "안",
    "Baek": "백", "Ryu": "류", "Bae": "배", "Cho": "조",
}
# A bare "이" reads as the pronoun "this" ("이는 요청함"), so a surname with no
# title in front of it gets 님: "Lee requested" -> "이 님은 요청함".
_SURNAME_KO = frozenset(_SURNAMES.values()) | frozenset(f"{v} 님" for v in _SURNAMES.values())
_SURNAME_EN = re.compile(r"(?<![A-Za-z0-9\-])(" + "|".join(_SURNAMES) + r")(?![A-Za-z0-9\-])")
_NAME_TITLES = {"mr", "mrs", "ms", "dr", "manager", "director", "engineer", "mgr"}
_PLACE_WORDS = {"street", "st", "avenue", "ave", "road", "rd", "drive", "lane", "place",
                "plaza", "center", "centre", "city", "hotel", "mall", "garage"}
# What a translator writes for a name it did not know (only used on the
# translator rung, which never saw the tags).
_SURNAME_WRONG = {"Park": "파크", "Kim": "킴", "Lee": "리", "Choi": "초이", "Jung": "융",
                  "Kang": "캉", "Seo": "세오", "Kwon": "콴"}
_KO_LINE_NO = re.compile(r"(?<![가-힣])라인\s*(\d{1,2})(?!\d|\s*(?:번|개|곳|대))")
_KO_PARTICLE_AFTER = r"(?=$|[^가-힣]|(?:은|는|이|가|을|를|와|과|의|에게|에|씨|님)(?![가-힣]))"


def _standalone_surnames(text: str) -> list[tuple[re.Match, bool]]:
    """(match, has_title) for capitalised table surnames that stand alone as a
    person: not part of a longer name ("Park Min-jun", "Min-jun Park"), a
    company ("Lee Manufacturing") or a place ("Industrial Park", "Park Street").
    `has_title` is true after Mr./Ms./Dr./Manager..., where the model already
    writes the Korean title."""
    found = []
    for m in _SURNAME_EN.finditer(text):
        nxt = re.match(r"\s+([A-Za-z][\w\-]*)", text[m.end():])
        if nxt and (nxt.group(1)[0].isupper() or nxt.group(1).lower() in _PLACE_WORDS):
            continue
        prev = re.search(r"([A-Za-z][\w\-]*)\.?\s+$", text[:m.start()])
        titled = bool(prev) and prev.group(1).lower() in _NAME_TITLES
        if prev and prev.group(1)[0].isupper() and not titled:
            continue
        found.append((m, titled))
    return found


def _pin_korean_forms(request):
    """`request` with every "Line N" and standalone surname swapped for a fixed
    tag that restores to 'N번 라인' / the Hangul surname (josa repaired by
    `restore`). Never touches text inside an existing tag."""
    import dataclasses
    from types import MappingProxyType

    text, pinned = request.protected_text, {}

    def tag(korean: str) -> str:
        key = f"[[P{900000 + len(pinned)}]]"
        pinned[key] = korean
        return key

    text = _LINE_NO_EN.sub(
        lambda m: tag(f"{_LINE_NUMBERS.get(m.group(1).lower(), m.group(1))}번 라인"), text)
    for m, titled in reversed(_standalone_surnames(text)):
        hangul = _SURNAMES[m.group(1)]
        text = text[:m.start()] + tag(hangul if titled else f"{hangul} 님") + text[m.end():]
    if not pinned:
        return request
    return dataclasses.replace(
        request, protected_text=text,
        protected_map=MappingProxyType({**request.protected_map, **pinned}))


def _repair_pinned_forms(ko: str, en: str) -> str:
    """The same two rules for Korean the live translator wrote from the plain
    English line (it never saw the tags)."""
    from terminology import _repair_josa_after, _term_final_kind

    if _LINE_NO_EN.search(en):
        ko = _KO_LINE_NO.sub(lambda m: f"{m.group(1)}번 라인", ko)
    for m, titled in _standalone_surnames(en):
        wrong = _SURNAME_WRONG.get(m.group(1))
        if wrong:
            hangul = _SURNAMES[m.group(1)] + ("" if titled else " 님")
            ko = re.sub(f"(?<![가-힣]){wrong}{_KO_PARTICLE_AFTER}", hangul, ko)
            ko = _repair_josa_after(ko, hangul, _term_final_kind(hangul))
    return ko


def _optional_in_korean(term: object) -> bool:
    """The company name and person names are not required in a Korean twin:
    the line may omit the subject, and MAPLEWORKS is written 메이플웍스(MAPLEWORKS) by code
    (`_mapleworks_korean`), not by the model."""
    term = str(term or "").strip()
    return (term.casefold().startswith("mapleworks") or term in _SURNAME_KO
            or bool(_NAME_LIKE.fullmatch(term)))


# Why a Korean reply was turned down, counted per reason for the whole process
# (no content): the rolling-minutes log line reports the delta of one Stop.
KOREAN_REJECTS: Counter = Counter()


def _reject(reason: str) -> None:
    KOREAN_REJECTS[reason] += 1
    return None


# -- the Korean line must state the English line's fact -------------------------------
# Cheap, conservative checks on what a reader can see: the same numbers, the
# same actor, the same polarity, and (only when both sides are unambiguous)
# the same tense. A mismatch is never a reason to blank a line: the caller asks
# the live translator once and keeps the model's line if that is no better.
_EN_FUTURE = re.compile(
    r"\b(?:will|shall|going to|plans? to|scheduled (?:to|for)|planned (?:to|for)|expected (?:to|by)|"
    r"due (?:on|by|in)|to be (?:\w+ed|sent|done|made|shipped|held|set)|next (?:week|month|meeting|time)|"
    r"upcoming)\b", re.I)
_EN_PAST = re.compile(
    r"\b(?:was|were|has been|have been|had been|did|completed|finished|delivered|installed|"
    r"received|shipped|arrived|replaced|resolved|fixed|passed|failed|done|"
    r"requested|mentioned|stated|confirmed|reported|noted|agreed|announced)\b", re.I)
_KO_PAST = re.compile(r"(?:했|였|었|았|됐|되었|왔|갔|쳤|났)(?:음|다|으며|고|습니다)")
_KO_FUTURE_WORD = re.compile(r"예정|계획|겠")
_KO_THING = re.compile(r"([가-힣])\s?것(?:[임이]|(?![가-힣]))")
_ORG_EN = {"mapleworks": re.compile(r"\bMAPLEWORKS\b", re.I), "cedarworks": re.compile(r"\bCedarworks\b", re.I)}
_ORG_KO = {"mapleworks": re.compile(r"MAPLEWORKS"), "cedarworks": re.compile(r"Cedarworks", re.I)}


def _ko_future(ko: str) -> bool:
    """A future ending: 예정, 계획, 겠, or a rieul/을 form before 것 (할 것, 보낼 것, 받을 것)."""
    if _KO_FUTURE_WORD.search(ko):
        return True
    for match in _KO_THING.finditer(ko):
        char = match.group(1)
        if char == "을" or (0xAC00 <= ord(char) <= 0xD7A3 and (ord(char) - 0xAC00) % 28 == 8):
            return True
    return False


def _digit_values(text: str) -> set[str]:
    from citations import normalize_digits
    return {value.replace(",", "") for value in _DIGIT_VALUE.findall(normalize_digits(text or ""))}


# Days, dates, an added action and a repeated word: what the Korean must keep
# or must not invent. A number, a day/date or a negation that changed is a
# different fact ("hard"): such a line is never kept as written.
HARD_MISMATCHES = frozenset({"number", "negation", "date"})
_EN_WEEKDAY = re.compile(r"\b(" + "|".join(_WEEKDAY_KO) + r")s?\b", re.I)
_EN_NEXT_WEEKDAY = re.compile(r"\bnext\s+(?:" + "|".join(_WEEKDAY_KO) + r")\b", re.I)
_EN_MONTH_DAY = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+\d{1,2}(?:st|nd|rd|th)?\b", re.I)
_EN_MONTH_NAME = re.compile(
    r"\b(january|february|march|april|june|july|august|september|october|november|december)\b", re.I)
_KO_WEEKDAY = re.compile(r"[월화수목금토일]요일")
_KO_MONTH = re.compile(r"(\d{1,2})월")
# English cue -> a Korean spelling that must be present
_REL_CUES = (
    (re.compile(r"\btomorrow\b", re.I), ("내일",)),
    (re.compile(r"\btoday\b", re.I), ("오늘", "금일", "당일")),
    (re.compile(r"\byesterday\b", re.I), ("어제", "전일")),
    (re.compile(r"\bnext\s+week\b", re.I), ("다음 주", "다음주", "차주")),
    (re.compile(r"\bnext\s+month\b", re.I), ("다음 달", "다음달", "익월")),
    (re.compile(r"\bthis\s+week\b", re.I), ("이번 주", "이번주", "금주")),
    (re.compile(r"\blast\s+week\b", re.I), ("지난 주", "지난주", "전주")),
    (re.compile(r"\bnext\s+meeting\b", re.I), ("다음 회의", "차기 회의")),
)
# Korean word -> the English that may license it (a word the English lacks is invented)
_REL_ADDED = (
    ("내일", re.compile(r"\btomorrow\b", re.I)),
    ("오늘", re.compile(r"\b(?:today|tonight|this (?:day|morning|afternoon))\b", re.I)),
    ("어제", re.compile(r"\byesterday\b", re.I)),
    ("이번 주", re.compile(r"\bthis\s+(?:week|coming)\b|\bcurrent week\b", re.I)),
    ("지난 주", re.compile(r"\b(?:last|previous|past)\s+week\b", re.I)),
)
_KO_ADDED = (   # (Korean action word, the English words that can justify it)
    (re.compile(r"검사|점검"), re.compile(
        r"inspect|check|test|examin|review|audit|verif|screen|gauge|measur|monitor|visual|qualif|"
        r"validat|confirm|sort|qc\b|quality|cmm|fai\b|ppap|defect|\bng\b", re.I)),
    (re.compile(r"폐기"), re.compile(r"scrap|discard|dispos|reject|quarantin|waste", re.I)),
    (re.compile(r"취소"), re.compile(r"cancel|void|withdr|abort|call(?:ed)? off", re.I)),
    (re.compile(r"거부|거절"), re.compile(r"reject|refus|den[yi]|declin|disapprov|turn(?:ed)? down", re.I)),
    (re.compile(r"승인"), re.compile(r"approv|accept|authori[sz]|sign|releas|\bok\b|okay|agree|clear", re.I)),
    (re.compile(r"교체"), re.compile(r"replac|swap|chang|exchang|substitut|switch|renew|new\b", re.I)),
    (re.compile(r"수리"), re.compile(r"repair|fix|rework|mend|restor|correct", re.I)),
    (re.compile(r"검증"), re.compile(r"verif|validat|confirm|prov|qualif|check|test|demonstrat|evidence", re.I)),
)
_KO_FUNCTION_WORDS = frozenset({"대한", "위한", "통한", "관한", "따른", "있는", "없는", "하는", "되는", "같은"})
_KO_STRONG_NEGATION = re.compile(r"않|(?<![가-힣])안\s|못\s|아니|불가|금지")
_EN_NEGATIVE_MEANING = re.compile(
    r"\b(?:not|never|cannot|unable|without|none|nothing|nobody|neither|nor|no|fail\w*|reject\w*|"
    r"stop\w*|cancel\w*|prohibit\w*|forbid\w*|miss\w*|lack\w*|absen\w*|shortage|insufficient|"
    r"unacceptable|invalid|incomplete|unresolved|refus\w*|declin\w*|halt\w*|block\w*|disapprov\w*|"
    r"avoid\w*|prevent\w*|eliminat\w*|zero|ng|deny|denied|void|abort\w*|out of spec)\b|n't\b",
    re.I)


def _required_korean(en: str) -> list[str]:
    """The Korean day, date and relative-day wording the English line demands."""
    out = []
    for match in _EN_NEXT_WEEKDAY.finditer(en):
        out.append("다음 주 " + _WEEKDAY_KO[match.group(0).split()[-1].lower()])
    for word in _EN_WEEKDAY.findall(en):
        out.append(_WEEKDAY_KO[word.lower()])
    out.extend(alts[0] for cue, alts in _REL_CUES if cue.search(en))
    for match in _EN_MONTH_DAY.finditer(en):
        out.append(f"{_MONTH_NUMBER[match.group(1).lower()]}월")
    for word in _EN_MONTH_NAME.findall(en):
        out.append(f"{_MONTH_NUMBER[word.lower()[:3]]}월")
    return list(dict.fromkeys(out))


def _date_mismatch(ko: str, en: str) -> bool:
    """A weekday, relative day or month of the English missing from the Korean,
    or one of those the Korean states and the English does not."""
    en_days = {_WEEKDAY_KO[w.lower()] for w in _EN_WEEKDAY.findall(en)}
    if en_days != set(_KO_WEEKDAY.findall(ko)):
        return True
    if _EN_NEXT_WEEKDAY.search(en) and not re.search(r"다음|차주", ko):
        return True
    if any(cue.search(en) and not any(alt in ko for alt in alts) for cue, alts in _REL_CUES):
        return True
    if any(word in ko and not licence.search(en) for word, licence in _REL_ADDED):
        return True
    en_months = {_MONTH_NUMBER[m.lower()[:3]] for m in _EN_MONTH_DAY.findall(en)}
    en_months |= {_MONTH_NUMBER[m.lower()[:3]] for m in _EN_MONTH_NAME.findall(en)}
    en_digits = _digit_values(en)
    return any(int(m) not in en_months and m not in en_digits for m in _KO_MONTH.findall(ko)) or any(
        f"{month}월" not in ko for month in en_months)


def _ko_adds_or_repeats(ko: str, en: str) -> bool:
    """An action the English never mentions (검사 for "rework"), or a Korean
    word said twice where the English says nothing twice ("토크 사양의 토크")."""
    if any(word.search(ko) and not cue.search(en) for word, cue in _KO_ADDED):
        return True
    keys = [w[:2] for w in re.findall(r"[가-힣]{2,}", re.sub(r"\[\[[^\]]*\]\]", " ", ko))
            if w[:2] not in _KO_FUNCTION_WORDS]
    if not any(keys.count(k) >= 2 for k in set(keys)):
        return False
    words = [w[:5] for w in re.findall(r"[a-z]{3,}", en.lower()) if w not in _SIM_STOP]
    return len(words) == len(set(words))


def _measurements(text: str) -> set[tuple]:
    """Keep physical quantities and tolerances separate from counts and dates."""
    from layer_a import extract_layer_a

    facts = extract_layer_a(text)
    counters = {None, "개", "대", "명", "회", "일", "주", "개월", "month", "months", "h", "min", "s"}
    values = {(q.value, q.unit) for q in facts.quantities if q.unit not in counters}
    values.update((t.nominal, t.plus, t.minus, t.unit) for t in facts.tolerances)
    return values


def _grounded_pair(en: str, ko: str | None, evidence: set[tuple]) -> bool:
    values = _measurements(en)
    if not values <= evidence or (ko and values != _measurements(ko)):
        return False
    # A statement may omit a measurement, but keeping its value without
    # the unit in both languages is still a different specification.
    if evidence:
        mentioned = _digit_values(en) | _spoken_number_values(en)
        required = mentioned & {item[0] for item in evidence}
        return required <= {item[0] for item in values}
    return True


def korean_mismatch(ko: str, en: str) -> str | None:
    """Why `ko` does not say what `en` says, or None. Reasons, in order:
    measurement (number or unit changed), actor (added organisation), tense (clear past
    against future, or the reverse, with no marker on the other side), number
    (a digit of the English missing from the Korean), negation (English
    negates and Korean does not, or the reverse), date (a day, month or
    relative day that changed), added (an action word or a repeated word the
    English does not have). A subject the Korean drops is never a mismatch."""
    if _measurements(en) != _measurements(ko):
        return "number"
    for org, pattern in _ORG_KO.items():
        if pattern.search(ko) and not _ORG_EN[org].search(en):
            return "actor"
    en_future, en_past = bool(_EN_FUTURE.search(en)), bool(_EN_PAST.search(en))
    ko_future, ko_past = _ko_future(ko), bool(_KO_PAST.search(ko))
    if en_past and not en_future and ko_future and not ko_past:
        return "tense"
    if en_future and not en_past and ko_past and not ko_future:
        return "tense"
    if not _digit_values(en) <= _digit_values(ko):
        return "number"
    if _EN_NEGATION.search(en) and not _KO_NEGATION.search(ko):
        return "negation"
    if _KO_STRONG_NEGATION.search(ko) and not _EN_NEGATIVE_MEANING.search(en):
        return "negation"
    if _date_mismatch(ko, en):
        return "date"
    if _ko_adds_or_repeats(ko, en):
        return "added"
    return None


# -- raw diarization labels never reach the minutes -----------------------------------
_LABEL = (r"(?:\b(?:Speaker|SPEAKER)[ _-]?\d+\b|\b(?:speaker|Spk|spk)_\d+\b|\bSPEAKER_[A-Z]\b|"
          r"\bSpeaker [A-Z]\b|(?:화자|발화자|발언자)\s*\d+)")
_SPEAKER_LABEL = re.compile(_LABEL)
_REPORT_LEAD = re.compile(
    rf"^\s*{_LABEL}(?:['’]s)?[,:]?\s+(?:also\s+)?(?:mentioned|said|says|noted|stated|explained|"
    r"reported|confirmed|added|asked|requested|suggested|pointed out|indicated|commented|"
    r"replied|answered|informed us|told us)\s+(?:that\s+)?(?P<rest>\S.*)$", re.S)
_LABEL_TAIL = re.compile(rf"\s*(?:\(\s*{_LABEL}\s*\)|,?\s+(?:by|from|per|according to)\s+{_LABEL})")
_ORG_NAME = {"mapleworks": "MAPLEWORKS", "cedarworks": "Cedarworks"}
# Room is also ordinary meeting content. Match the capture label only as a
# requester, and preserve grounded uses of the word.
_ROOM_REQUESTER = re.compile(r"^Room\s+(?:asked|requested|asks|requests)\b", re.I)
_ROOM_SUBJECT_KO = re.compile(r"^(?:룸|Room)(?:은|는|이|가)\s", re.I)
_ROOM_WORD = re.compile(r"\broom\b", re.I)


def has_speaker_label(text: object) -> bool:
    return bool(_SPEAKER_LABEL.search(str(text or "")))


def _numeric_comparison(body: str) -> str | None:
    left, _, right = body.partition(" with " if " with " in body else " to ")
    # Require two measured sides, not an infinitive such as "plans to cut costs".
    if _DIGIT_VALUE.search(left) and _DIGIT_VALUE.search(right):
        return f"The comparison was between {left} and {right}"
    return None


def scrub_speaker_labels(text: str, who: str = "unknown") -> str | None:
    """`text` without a raw diarization label ("Speaker 7", "SPEAKER_03",
    "화자 2"), or None when no honest sentence is left. A leading "<label>
    said (that)" is dropped (the fact stands without a subject); "by <label>"
    and "(<label>)" are dropped; any other label becomes the organisation of
    the cited speaker when that is known (`who`), else the line is refused."""
    out = str(text or "")
    if not _SPEAKER_LABEL.search(out):
        return out
    for _ in range(3):
        lead = _REPORT_LEAD.match(out)
        if not lead:
            break
        out = lead.group("rest")
    out = _LABEL_TAIL.sub("", out)
    if who not in _ORG_NAME:
        comparison = re.fullmatch(rf"\s*{_LABEL}\s+compared\s+(.+)", out)
        if comparison:
            out = _numeric_comparison(comparison[1]) or out
    if _SPEAKER_LABEL.search(out):
        org = _ORG_NAME.get(who)
        if org is None:
            return None
        out = _SPEAKER_LABEL.sub(org, out)
    out = re.sub(r"\s+", " ", out).strip(" ,:")
    out = re.sub(r"\s+([.,])", r"\1", out)
    if len(out.split()) < 2:
        return None
    return out[0].upper() + out[1:]


def _scrub_headline(text: str, fallback: str) -> str:
    """A title with its label removed; its first words of `fallback` if nothing is left."""
    cleaned = re.sub(r"\s+", " ", _SPEAKER_LABEL.sub("", str(text or ""))).strip(" ,:-")
    cleaned = re.sub(r"^['’]s\b\s*", "", cleaned)
    if not cleaned:
        cleaned = " ".join(str(fallback or "").split()[:5]).rstrip(".")
    return cleaned[:1].upper() + cleaned[1:]


_TAG_ONLY = re.compile(r"\[\[[A-Z]\d+\]\]")


def _approval_deadline(ko: str, en: str) -> str:
    if re.fullmatch(r"(?:please )?(?:do not|don't|never) ship [^.!?;]+ before approval[.!]?", en, re.I):
        # An explicit hold is not a statement that there is nothing to ship.
        if re.match(r"승인\s*(?:이?전)\s", ko):
            return re.sub(r"(출고|출하)할\s*것\s*없음(?=[.!]?$)", r"\1 금지", ko)
    if re.search(r"\buntil approval[.!]?$", en, re.I) and len(re.findall(r"\bapproval\b", en, re.I)) == 1:
        return re.sub(r"(?<![가-힣])승인\s*(?:이?후|이?전)까지", "승인까지", ko)
    return ko


def _introduced_script(ko: str, en: str) -> bool:
    from translate_validators import _FOREIGN_SCRIPT_RE

    return any(ch not in en for ch in _FOREIGN_SCRIPT_RE.findall(ko))


def _accept_korean(ko: str, en: str, kind: str, request, engine, raw_rows: set[str]) -> str | None:
    """The cleaned Korean line, or None when it is not an acceptable twin of
    `en`. Hard rules: it must be Korean, keep every protected-term tag, leave
    no placeholder, never equal a transcript row, and add no number the
    English line does not have. Polite endings are repaired to report style.
    Every refusal is counted by reason in KOREAN_REJECTS."""
    from terminology import contains_placeholder_residue

    ko = (ko or "").strip()
    # A title made only of fixed terms comes back as bare tags ("[[G30]]"):
    # that is Korean once restored, so only a reply with Latin words left over
    # and no Hangul is refused here.
    if not ko or not (_has_hangul(ko) or not re.search(r"[A-Za-z]", _TAG_ONLY.sub("", ko))):
        return _reject("no_hangul")
    if has_speaker_label(ko):
        return _reject("speaker_label")
    # MAPLEWORKS and person names may be dropped (Korean drops the subject, or says
    # 메이플웍스); every other protected or glossary term must come through.
    required = [tag for tag, term in request.protected_map.items()
                if not _optional_in_korean(term)]
    if any(tag not in ko for tag in (*required, *request.glossary_map)):
        return _reject("missing_tag")
    restored = engine.restore(ko, "en-ko", request)
    if contains_placeholder_residue(restored):
        return _reject("placeholder_residue")
    restored = _clean_generated_text(_normalize_polite_ko(_approval_deadline(restored, en)))
    restored = restored.rstrip(".") + "." if kind == "line" else restored.rstrip(".")
    if not _has_hangul(restored):
        return _reject("no_hangul")
    if _ROOM_SUBJECT_KO.match(restored) and not _ROOM_WORD.search(en):
        return _reject("speaker_label")
    if _introduced_script(restored, en):
        return _reject("foreign_script")
    if _norm_row(restored) in raw_rows:
        return _reject("equals_transcript_row")
    if not _numbers_are_grounded(restored, en):
        return _reject("ungrounded_number")
    return restored


def _norm_row(text: str) -> str:
    return re.sub(r"[\s.,!?]+", "", str(text or "")).casefold()


def _accept_translated(ko: str, en: str, kind: str, raw_rows: set[str]) -> str | None:
    """The live translator already restored its terms; apply only the checks
    that do not depend on tags: Korean, no placeholder, report-style ending,
    not a transcript row, no number the English line lacks."""
    from terminology import contains_placeholder_residue

    ko = str(ko or "").strip()
    if not ko:
        return _reject("translator_empty")
    if not _has_hangul(ko) or contains_placeholder_residue(ko):
        return _reject("translator_not_korean")
    if _introduced_script(ko, en):
        return _reject("foreign_script")
    if has_speaker_label(ko):
        return _reject("speaker_label")
    ko = _approval_deadline(ko, en)
    ko = _clean_generated_text(_normalize_polite_ko(_repair_pinned_forms(ko, en)))
    ko = ko.rstrip(".") + "." if kind == "line" else ko.rstrip(".")
    if not _has_hangul(ko):
        return _reject("translator_not_korean")
    if _ROOM_SUBJECT_KO.match(ko) and not _ROOM_WORD.search(en):
        return _reject("speaker_label")
    if _POLITE_KO_ENDING.search(ko.strip()):
        return _reject("polite_ending")
    if _norm_row(ko) in raw_rows:
        return _reject("equals_transcript_row")
    if not _numbers_are_grounded(ko, en):
        return _reject("ungrounded_number")
    return ko


def _normalized_request(point: dict, line_map: dict, raw_rows: set[str]) -> str | None:
    """Preserve the Korean object of a request across the English round trip."""
    ids = point.get("source_line_ids") or []
    if point.get("kind") != "request" or len(ids) != 1:
        return None
    entry = line_map.get(ids[0], {})
    en = re.sub(r"^please ", "", point["text"], flags=re.I)
    if (entry.get("lang") != "ko" or entry.get("unclear")
            or ("please " + en).casefold() != (entry.get("translation") or "").strip().casefold()):
        return None
    import config
    source = entry["original"].strip()
    if config.scrub_counterparty_name(source) != source:
        return None
    match = re.fullmatch(r"([가-힣A-Za-z0-9 /-]+[을를] )(공유|확인|검토|제공)해 *주세요[.!]?", source)
    verbs = {"공유": "share ", "확인": "confirm ", "검토": "review ", "제공": "provide "}
    if not match or not en.lower().startswith(verbs[match[2]]):
        return None
    ko = _accept_translated(match[1] + match[2] + "할 것.", en, "line", raw_rows)
    return ko if ko and not korean_mismatch(ko, en) else None


def add_korean_twins(minutes: dict, line_map: dict[int, dict], *, client,
                     model: str | None = None, engine=None,
                     translator=None, max_reply_tokens: int | None = None) -> dict:
    """Write the Korean line for every English minute line, from the finished
    English text. Exact paired requests can use a normalized Korean ending.
    Other lines use one batched JSON call at
    temperature 0, with glossary and protected terms passed as tags and
    restored in code. A line that comes back unusable is asked for again,
    then alone, then translated by the live en->ko translator; a line nothing
    can render is left out of BOTH languages, so a pair is never half. The
    Korean step never fails the packet: if no Korean can be had at all the
    English minutes stand alone (`_korean_unavailable`). English or raw speech
    is never printed as the Korean line."""
    if engine is None:
        from terminology import TerminologyEngine
        engine = TerminologyEngine()
    if client is None:
        client = ollama_client.client(OLLAMA_HOST)
    use_model = model or MINUTES_MODEL
    # Keep headings together so the model doesn't skip one between bullets.
    # Each target holds its destination, so document order stays unchanged.
    targets = sorted(_korean_targets(minutes), key=lambda t: t[3] == "line")
    # Canonicalize approved names before Korean generation can transliterate them.
    # The source transcript and citation map remain unchanged.
    for holder, en_key, _, _ in targets:
        if holder.get(en_key):
            holder[en_key] = engine.apply_proper_noun_corrections(
                holder[en_key], "en", log=False, allow_change=preserves_name_facts)
    raw_rows = {_norm_row(value) for entry in line_map.values()
                for value in (entry.get("original"), entry.get("translation")) if value}
    paired = _paired_closing_korean(minutes, line_map, engine)
    remaining = []
    for target in targets:
        point, _, ko_key, _ = target
        if id(point) in paired:
            point[ko_key] = paired[id(point)]
            continue
        ko = _normalized_request(point, line_map, raw_rows)
        if ko:
            point[ko_key] = ko
        else:
            remaining.append(target)
    pending = {n: t for n, t in enumerate(remaining, start=1)
               if str(t[0].get(t[1]) or "").strip()}
    all_lines = dict(pending)
    requests = {n: _pin_korean_forms(engine.protect_request(str(t[0][t[1]]), "en-ko"))
                for n, t in pending.items()}
    schema = minutes_resources.korean_schema()
    # Korean that parsed but contradicts its English line: n -> (the least wrong
    # Korean so far, why). A hard reason (number, negation, day or date) is a
    # different fact and never survives the ladder.
    suspect: dict[int, tuple[str, str]] = {}

    def consider(n: int, ko: str, reason: str) -> None:
        old = suspect.get(n)
        if old is None or (reason in HARD_MISMATCHES) < (old[1] in HARD_MISMATCHES):
            suspect[n] = (ko, reason)

    def ask_strict(n: int) -> None:
        """The one stricter retry of a line whose Korean changed a fact: the
        same call, one line, with the required day / date wording spelled out."""
        holder, en_key, ko_key, kind = all_lines[n]
        required = _required_korean(str(holder[en_key]))
        payload = json.dumps(
            {"lines": [{"id": n, "type": kind, "en": requests[n].protected_text}]},
            ensure_ascii=False, separators=(",", ":"))
        instructions = _KO_STRICT
        if required:
            instructions += f"Required wording in this line: {', '.join(required)}.\n\n"
        replies = _chat_json_call(
            client, use_model,
            minutes_resources.korean_prompt(_neutralize_transcript(payload),
                                            retry_instructions=instructions),
            temperature=0.0, schema=schema, parser=_parse_korean_json,
            max_reply_tokens=max_reply_tokens,
            resident_reply_tokens=2048 if len(payload.encode()) <= 600 else None)
        accepted = _accept_korean(
            (replies or {}).get(n, ""), str(holder[en_key]), kind, requests[n], engine, raw_rows)
        if accepted is None:
            return
        reason = korean_mismatch(accepted, str(holder[en_key]))
        if reason is None:
            holder[ko_key] = accepted
            suspect.pop(n, None)
        else:
            consider(n, accepted, reason)

    def ask(batch: list[int], *, first_pass=False) -> None:
        payload = json.dumps(
            {"lines": [{"id": n, "type": pending[n][3],
                        "en": requests[n].protected_text} for n in batch]},
            ensure_ascii=False, separators=(",", ":"))
        replies = _chat_json_call(
            client, use_model, minutes_resources.korean_prompt(
                _neutralize_transcript(payload),
                headings_only=first_pass and all(pending[n][3] in ("title", "headline") for n in batch),
            ),
            temperature=0.0, schema=schema, parser=_parse_korean_json,
            max_reply_tokens=max_reply_tokens,
            resident_reply_tokens=2048 if len(payload.encode()) <= 600 else None)
        if not replies:
            KOREAN_REJECTS["no_reply"] += 1
            return
        # An omitted line can renumber all later translations. Retry the batch.
        if replies.keys() != set(batch):
            KOREAN_REJECTS["batch_ids"] += 1
            return
        for n, ko in replies.items():
            holder, en_key, ko_key, kind = pending[n]
            accepted = _accept_korean(
                ko, str(holder[en_key]), kind, requests[n], engine, raw_rows)
            if accepted is None:
                continue
            reason = korean_mismatch(accepted, str(holder[en_key])) if kind == "line" else None
            if reason:   # a different fact: asked once more, strictly, then the live translator
                KOREAN_REJECTS[f"mismatch_{reason}"] += 1
                consider(n, accepted, reason)
            else:
                holder[ko_key] = accepted
            del pending[n]

    for _attempt in range(_KO_ATTEMPTS):
        if not pending:
            break
        for batch in _korean_batches(pending, requests, _KO_BATCH_TOKENS >> _attempt):
            ask(batch, first_pass=_attempt == 0)
    for n in list(pending):  # one last single-line attempt per stubborn line
        ask([n])
    for n in list(suspect):   # one stricter model retry per line that changed a fact
        ask_strict(n)
    if pending or suspect:
        rungs = {**{n: pending[n] for n in pending}, **{n: all_lines[n] for n in suspect}}
        # the translator never sees tags: "Line Three" goes in as "Line 3", which
        # `_repair_pinned_forms` turns into "3번 라인"
        sources = [_LINE_NO_EN.sub(lambda m: f"Line {_LINE_NUMBERS.get(m.group(1).lower(), m.group(1))}",
                                   str(t[0][t[1]])) for t in rungs.values()]
        for n, ko in zip(list(rungs), doc_language.render_korean(sources, translator)):
            holder, en_key, ko_key, kind = rungs[n]
            accepted = _accept_translated(ko, str(holder[en_key]), kind, raw_rows)
            if accepted is None:
                continue
            reason = korean_mismatch(accepted, str(holder[en_key])) if kind == "line" else None
            pending.pop(n, None)
            if reason:
                consider(n, accepted, reason)
            else:
                holder[ko_key] = accepted
                suspect.pop(n, None)
    for n, (ko, reason) in suspect.items():
        if reason in HARD_MISMATCHES:   # a changed number, day, date or negation is left out, never written
            KOREAN_REJECTS[f"left_out_{reason}"] += 1
            pending[n] = all_lines[n]
        else:
            all_lines[n][0][all_lines[n][2]] = ko
    if not pending:
        return minutes
    body_missing = any(all_lines[n][3] != "title" for n in pending)
    body_done = len(remaining) < len(targets) or any(n not in pending and all_lines[n][3] != "title"
                    for n in all_lines)
    if body_missing and not body_done:
        print("[minutes] Korean unavailable for every line; English minutes kept",
              flush=True)
        minutes["_korean_unavailable"] = True
        return minutes
    _leave_out_unpaired(minutes)
    return minutes


def _leave_out_unpaired(minutes: dict) -> None:
    """Drop every English line that has no Korean twin, from both languages."""
    dropped = 0
    lost_points = 0
    topics = []
    for topic in minutes.get("topics") or []:
        points = []
        for point in topic.get("points") or []:
            if not point.get("text_ko"):
                lost_points += 1
                dropped += 1
                continue
            subs = [sub for sub in point.get("sub") or [] if sub.get("text_ko")]
            dropped += len(point.get("sub") or []) - len(subs)
            point["sub"] = subs
            points.append(point)
        topic["points"] = points
        if not topic.get("headline_ko") or not points:
            lost_points += len(points)
            dropped += 1 + len(points)
            continue
        topics.append(topic)
    minutes["topics"] = topics
    if lost_points:
        minutes["points_dropped_unpaired"] = minutes.get("points_dropped_unpaired", 0) + lost_points
    if not minutes.get("meeting_title_ko"):
        # A generic but real title keeps the pair whole; the document's own
        # dated heading already says what the meeting is.
        minutes["meeting_title"], minutes["meeting_title_ko"] = "Meeting", "회의"
        dropped += 1
    print(f"[minutes] {dropped} line(s) had no Korean twin and were left out of "
          "both documents", flush=True)


def _korean_batches(pending: dict, requests: dict, budget: int) -> list[list[int]]:
    batches: list[list[int]] = []
    current: list[int] = []
    used = 0
    for n in pending:
        length = len(requests[n].protected_text)
        cost = int(length * 0.8) + length // 3 + 28  # reply + input tokens
        if current and used + cost > budget:
            batches.append(current)
            current, used = [], 0
        current.append(n)
        used += cost
    if current:
        batches.append(current)
    return batches


# --------------------------------------------------------------------------
# §5.4 citation gate
# --------------------------------------------------------------------------

_MONTH_NUMBERS = {
    name: str(index) for index, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun",
         "jul", "aug", "sep", "oct", "nov", "dec"), start=1)
}


def _cited_text(ids: list[int], line_map: dict[int, dict]) -> str:
    return " ".join(
        f"{line_map[i].get('original', '')} {line_map[i].get('translation', '')}"
        for i in ids
    )


_NUMBER_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_NUMBER_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
                "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_NUMBER_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
                    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}


def _spoken_number_values(text: str) -> set[str]:
    """The values of the English number words in `text` ("eight" -> 8,
    "twenty five" -> 25, "one thousand two hundred" -> 1200, "first" -> 1).
    The English line keeps a number written out, the Korean line writes the
    digit; both say the same number."""
    values: set[str] = set()
    total = current = 0
    last = None

    def flush() -> None:
        nonlocal total, current, last
        if last is not None:
            values.add(str(total + current))
        total = current = 0
        last = None

    for word in re.findall(r"[a-z]+", str(text or "").lower()):
        if word in _NUMBER_ORDINALS:
            flush()
            values.add(str(_NUMBER_ORDINALS[word]))
        elif word in _NUMBER_UNITS:
            value = _NUMBER_UNITS[word]
            if not ((last in ("hundred", "thousand") and value) or (last == "tens" and 0 < value < 10)):
                flush()
            current += value
            last = "unit" if value < 10 else "teen"
        elif word in _NUMBER_TENS:
            if last not in ("hundred", "thousand"):
                flush()
            current += _NUMBER_TENS[word]
            last = "tens"
        elif word == "hundred" and last == "unit":
            current *= 100
            last = "hundred"
        elif word == "thousand" and last is not None:
            total += current * 1000
            current = 0
            last = "thousand"
        else:
            flush()
    flush()
    return values


def _numbers_are_grounded(text: str, evidence: str) -> bool:
    """Every Arabic number in authored text must occur in its cited source.

    Punctuation around a number is presentation, so `1,000` and `1000` are
    compared after removing commas. An English number word grounds the digit
    that says the same number ("eight days" grounds 8일): the English minutes
    keep a spoken number written out, the Korean line writes the digit.
    """
    from citations import normalize_digits

    evidence = normalize_digits(evidence or "")
    text = normalize_digits(text or "")
    source_values = {value.replace(",", "")
                     for value in _DIGIT_VALUE.findall(evidence)}
    source_values.update(_spoken_number_values(evidence))
    evidence_lower = (evidence or "").lower()
    source_values.update(
        number for month, number in _MONTH_NUMBERS.items()
        if re.search(rf"\b{month}(?:\.|[a-z]+)?\b", evidence_lower)
    )
    return all(value.replace(",", "") in source_values
               for value in _DIGIT_VALUE.findall(text))


def _open_item_is_grounded(number: int, evidence: str) -> bool:
    from citations import normalize_digits

    evidence = normalize_digits(evidence or "")
    escaped = re.escape(str(number))
    patterns = (
        rf"\bopen\s*item\s*(?:number|no\.?\s*)?#?\s*{escaped}(?!\d)",
        rf"\bitem\s*#\s*{escaped}(?!\d)",
        rf"오픈\s*아이템\s*(?:번호|#)?\s*{escaped}(?!\d)",
    )
    return any(re.search(pattern, evidence or "", re.IGNORECASE)
               for pattern in patterns)

# A minute that says "TBD" or "unclear" is a placeholder, not a minute: the
# point is left out rather than printed.
_PLACEHOLDER_TEXT = re.compile(r"\bTBD\b|\bunclear\b|\bplaceholder\b", re.IGNORECASE)


def _reverses_prohibition(text: str, ids: list[int], line_map: dict[int, dict]) -> bool:
    """Catch a copied instruction with only its leading prohibition removed."""
    if len(ids) != 1:
        return False
    row = line_map[ids[0]]
    source = row.get("translation") if row.get("lang") == "ko" else row.get("original")
    instruction = re.fullmatch(
        r"(?:please\s+)?(?:do not|don't|don’t|never)\s+(.+)", (source or "").strip(), re.I)
    if not instruction:
        return False
    return (instruction[1].rstrip(".!").casefold() == text.strip().rstrip(".!").casefold())


def _continues_comparison(text: str, first: dict, following: dict) -> bool:
    """A caption can end mid-comparison even when ASR supplies a period."""
    if (first.get("lang") != "en" or following.get("lang") != "en"
            or not first.get("speaker") or first["speaker"] != following.get("speaker")
            or following.get("unclear")):
        return False
    if isinstance(first.get("line_id"), int) and following.get("line_id") != first["line_id"] + 1:
        return False
    tail = re.search(r"\b([a-z]+)\s+(above|below|under|over)\.?\s*$",
                     (first.get("original") or "").lower())
    head = re.match(r"([a-z]+)\b", (following.get("original") or "").strip())
    if not tail or not head:
        return False
    subject, comparison = tail.groups()
    return bool(re.search(
        rf"\b{subject}\s+(?:(?:is|are|was|were)\s+)?{comparison}\s+{head[1]}\b", text.lower()))


def _bare_count(text: str) -> bool:
    """Counting alone cannot establish a decision, opinion or assignment."""
    if re.search(r"[^\w\s.,!?]", text):
        return False
    words = set(re.findall(r"\w+", text.casefold())) - {"or", "and"}
    return bool(words) and all(w.isdecimal() or w in _NUMBER_UNITS or w in _NUMBER_TENS
                               for w in words)


def _anonymous_report(point: dict, source: str) -> dict:
    """Rebuild a labelled report only when one cited sentence states it directly."""
    from rolling_summary import shipping_hold

    report = re.match(rf"^{_LABEL}\s+(compared|agreed to|prohibited shipping)\b",
                      str(point.get("text") or ""))
    if not report or point.get("who") in _ORG_NAME or has_speaker_label(source):
        return point
    verb = report[1]
    if verb == "prohibited shipping" and shipping_hold(source):
        kind, text = "request", source
    elif verb == "agreed to" and (match := re.fullmatch(
            r"We agreed to ([^.!?;\n]+[.!]?)", source, re.I)):
        kind, text = "decision", _capitalize(match[1])
    elif verb == "compared" and (match := re.fullmatch(
            r"We compared ([^.!?;\n]+[.!]?)", source, re.I)):
        kind, text = "fact", _numeric_comparison(match[1])
        if not text:
            return point
    else:
        return point
    return {"text": text, "kind": kind, "who": "unknown", "sub": [],
            "source_line_ids": point["source_line_ids"]}


def _explicit_correction(point: dict, line_map: dict[int, dict]) -> dict:
    """Recover the original instruction and its explicit adjacent correction."""
    from rolling_summary import cancelled_shipment, corrected_quantity, revised_action

    ids = point.get("source_line_ids") or []
    if len(ids) not in (1, 2) or not all(isinstance(i, int) for i in ids):
        return point
    if len(ids) == 2 and (abs(ids[0] - ids[1]) != 1 or point.get("sub")):
        return point
    starts = (min(ids),) if len(ids) == 2 else (ids[0], ids[0] - 1)
    for first in starts:
        rows = [line_map.get(i) for i in (first, first + 1)]
        if any(not row or row.get("unclear") for row in rows):
            continue
        old, correction = [str(row.get("translation" if row.get("lang") == "ko" else "original")
                               or "").strip() for row in rows]
        revoked = cancelled_shipment(correction)
        if (revoked and first in ids and not point.get("sub")
                and old.rstrip(".!").casefold() == revoked):
            return dict(text=correction, kind="request", who="unknown",
                        source_line_ids=[first + 1], sub=[])
        revision = revised_action(old, correction)
        if revision and not point.get("sub"):
            # A model may narrate the old and new instructions as separate facts.
            # Both refer to the same verified correction, even if cited separately.
            kind = "action" if revision[1] or point.get("kind") == "action" else "request"
            return dict(text=revision[0], kind=kind, who="unknown",
                        source_line_ids=[first, first + 1], sub=[])
        if len(ids) == 2:
            return point
        current = corrected_quantity(old, correction)
        if not current or any(sub.get("text") != correction for sub in point.get("sub") or []):
            continue
        prior = old.rstrip(".!")
        text = str(point.get("text") or "").strip().rstrip(".!")
        if text.casefold() not in (prior.casefold(), current.casefold()):
            continue
        revised = dict(point, source_line_ids=[first, first + 1], sub=[])
        if text.casefold() != current.casefold():
            revised["text"] = _capitalize(current) + "."
            revised.pop("text_ko", None)
        return revised
    return point


def validate_citations(minutes: dict, line_map: dict[int, dict], *, allow_empty: bool = False) -> dict:
    """Keep only transcript-cited content and evidence-bound open-item ids.

    Points (including their Korean twins) must cite real source lines. Any
    Arabic number in a point or inherited sub-point must occur in those lines.
    Topics left empty are dropped. An optional open-item suffix survives only
    when its own citations explicitly say that number is an open item.
    """
    result_topics = []
    dropped_uncited = 0
    for topic in minutes.get("topics", []):
        kept_points = []
        for point in topic.get("points", []):
            point = _explicit_correction(point, line_map)
            ids = point.get("source_line_ids") or []
            if not ids or any(i not in line_map or (
                    line_map[i].get("lang") == "ko" and line_map[i].get("citation_marker")
            ) for i in ids):
                dropped_uncited += 1
                continue
            if len(ids) == 1:
                row = line_map[ids[0]]
                key = "translation" if row.get("lang") == "ko" else "original"
                source = str(row.get(key) or "").strip()
                if (point.get("kind") == "decision" and re.search(r"\b(?:is|are) due\b", source, re.I)
                        and not re.match(r"(?:we|both sides|the team) (?:agreed|decided)\b", source, re.I)):
                    point = dict(point, kind="fact")
                if _AGENDA_TRANSITION.fullmatch(source) or _bare_count(source):
                    dropped_uncited += 1
                    continue
                if not row.get("unclear") and not point.get("sub"):
                    point = _anonymous_report(point, source)
                    if (
                        point.get("kind") == "request" and row.get("speaker") == "Room"
                        and not _ROOM_REQUESTER.match(source)
                        and not _ROOM_SUBJECT_KO.match(str(row.get("original") or ""))
                        and (_ROOM_REQUESTER.match(str(point.get("text") or ""))
                             or _ROOM_SUBJECT_KO.match(str(point.get("text_ko") or "")))
                    ):
                        # The cited imperative gives the request, not a person
                        # named Room. Rebuild both languages from this evidence.
                        request = re.fullmatch(r"please\s+([^.!?;\n]+[.!]?)", source, re.I)
                        if not request:
                            dropped_uncited += 1
                            continue
                        point = dict(point, text=_capitalize(request[1]))
                        point.pop("text_ko", None)
            if _PLACEHOLDER_TEXT.search(str(point.get("text") or "")):
                dropped_uncited += 1
                continue
            point_text = scrub_speaker_labels(str(point.get("text") or ""), point.get("who"))
            if point_text is None or has_speaker_label(point.get("text_ko")):
                dropped_uncited += 1   # no honest sentence is left without the label
                continue
            point = dict(point, text=point_text)
            cited_text = _cited_text(ids, line_map)
            # A translation with the wrong unit cannot vouch for the same error in minutes.
            measurements = set().union(*(_measurements(line_map[i].get("original") or "") for i in ids))
            if (not _grounded_pair(point_text, point.get("text_ko"), measurements)
                    or _reverses_prohibition(point_text, ids, line_map)
                    or not _numbers_are_grounded(point_text, cited_text)
                    or not _numbers_are_grounded(point.get("text_ko", ""),
                                                 cited_text)):
                dropped_uncited += 1
                continue
            kept_subs = []
            for sub in point.get("sub", []) or []:
                if _PLACEHOLDER_TEXT.search(str(sub.get("text") or "")):
                    continue
                sub_text = scrub_speaker_labels(str(sub.get("text") or ""), point.get("who"))
                if sub_text is None or has_speaker_label(sub.get("text_ko")):
                    continue
                sub = dict(sub, text=sub_text)
                if (not _grounded_pair(sub_text, sub.get("text_ko"), measurements)
                        or _reverses_prohibition(sub_text, ids, line_map)
                        or not _numbers_are_grounded(sub_text, cited_text)
                        or not _numbers_are_grounded(sub.get("text_ko", ""),
                                                     cited_text)):
                    continue
                kept_subs.append(sub)
            new_point = dict(point)
            new_point["sub"] = kept_subs
            # Extend attribution only after all grounding checks on the original evidence.
            if len(ids) == 1 and isinstance(ids[0], int) and _continues_comparison(
                    point_text, line_map[ids[0]], line_map.get(ids[0] + 1, {})):
                new_point["source_line_ids"] = [ids[0], ids[0] + 1]
            kept_points.append(new_point)
        if kept_points:
            new_topic = dict(topic)
            new_topic["points"] = kept_points
            if has_speaker_label(new_topic.get("headline")) or has_speaker_label(new_topic.get("headline_ko")):
                new_topic["headline"] = _scrub_headline(new_topic.get("headline"), kept_points[0]["text"])
                new_topic.pop("headline_ko", None)   # its twin is written again from the clean title
            open_item_number = new_topic.get("open_item_number")
            open_item_ids = new_topic.get("open_item_source_line_ids") or []
            if (open_item_number is not None
                    and (any(i not in line_map for i in open_item_ids)
                         or not _open_item_is_grounded(
                             open_item_number,
                             _cited_text(open_item_ids, line_map)))):
                new_topic.pop("open_item_number", None)
                new_topic.pop("open_item_source_line_ids", None)
            result_topics.append(new_topic)

    if not result_topics and not allow_empty:
        raise RuntimeError("minutes extraction produced no citable content")

    result = dict(minutes)
    result["topics"] = result_topics
    result["points_dropped_uncited"] = dropped_uncited
    if result_topics and (has_speaker_label(result.get("meeting_title")) or has_speaker_label(result.get("meeting_title_ko"))):
        result["meeting_title"] = _scrub_headline(result.get("meeting_title"), "Meeting")
        result.pop("meeting_title_ko", None)
    return result


def _utterance_key(row):
    import math
    from full_retranscribe import _stamp

    clock = row.get("wall_ts")
    start = row.get("audio_start")
    if "wall_ts" not in row and type(start) in (int, float) and math.isfinite(start):
        # Full retranscription renders audio offsets in place of wall time.
        clock = _stamp(start)
    return clock, row.get("lang"), row.get("asr_text"), row.get("mt_text")


def _closing_brief_candidates(line_map, final_line_id, utterances):
    """Keep citation IDs while allowing an earlier recovered turn appended at Stop."""
    ordered = sorted(line_map.items())
    if final_line_id is not None and ordered[-1][1].get("line_id") != final_line_id:
        return

    def audio_span(entry):
        matches = [
            row for row in utterances
            if _utterance_key(row) == (entry.get("ts"), entry.get("lang"),
                                       entry.get("original"), entry.get("translation"))
        ]
        if len(matches) != 1:
            return None
        row = matches[0]
        start, end = row.get("audio_start"), row.get("audio_end")
        if (type(start) in (int, float) and type(end) in (int, float)
                and 0 <= start < end < float("inf")):
            return start, end, row.get("recovered") is True
        return None

    # A correction can finish after the apparent closing lines, even if
    # transcript assembly put it earlier. Check the latest audio against the
    # closing rows only. Earlier unclear rows may lack a numbered citation.
    latest_end = max((row["audio_end"] for row in utterances
                      if type(row.get("audio_end")) in (int, float)), default=None)
    for last in (len(ordered), len(ordered) - 1):
        skipped = audio_span(ordered[-1][1]) if last < len(ordered) else None
        if last < len(ordered) and (not skipped or not skipped[2]):
            return
        for count in range(_MAX_POINTS_PER_TOPIC, 2, -1):
            if last < count:
                continue
            candidate = ordered[last - count:last]
            rows = [row for _, row in candidate]
            if final_line_id is not None and [row.get("line_id") for row in rows] != list(
                    range(final_line_id - (len(ordered) - last) - count + 1,
                          final_line_id - (len(ordered) - last) + 1)):
                continue
            if skipped:
                bounds = [audio_span(row) for row in rows]
                if any(span is None or span[0] < skipped[1] for span in bounds):
                    continue
                if any(left[0] > right[0] for left, right in zip(bounds, bounds[1:])):
                    continue
            if latest_end is not None and not any(
                    (span := audio_span(row)) and span[1] == latest_end for row in rows):
                continue
            yield dict(candidate)


def _validated_closing_brief(line_map: dict, *, final_line_id=None, utterances=(), engine=None, candidates=None) -> tuple[dict, dict] | None:
    """Return a source-grounded closing brief only when both languages validate."""
    if len(line_map) <= _MAX_POINTS_PER_TOPIC:
        return
    from rolling_summary import nonbinding_brief_context

    if nonbinding_brief_context(value for row in line_map.values()
                                for value in (row.get("original"), row.get("translation"))):
        return None
    for tail in (_closing_brief_candidates(line_map, final_line_id, utterances)
                 if candidates is None else candidates):
        if any(e.get("citation_marker") for e in tail.values()):
            continue
        # Older captions can have object-first English. Normalize only the
        # derived brief, after matching the untouched rows to their audio.
        for i, row in tail.items():
            source = row.get("original") or ""
            if row.get("lang") != "ko" or "결과" not in source or not row.get("translation"):
                continue
            from translate_validators import repair_result_request_subject
            if engine is None:
                from terminology import TerminologyEngine
                engine = TerminologyEngine()
            english = repair_result_request_subject(source, row["translation"], engine.protect_request(source))
            tail[i] = dict(row, translation=english)
        brief = _brief_minutes(tail)
        if brief:
            break
    else:
        return

    closing = brief["topics"][0]
    raw = {_norm_row(v) for e in tail.values() for v in (e["original"], e.get("translation")) if v}
    for point in closing["points"]:
        if _has_hangul(point["text"]):
            return
        row = tail[point["source_line_ids"][0]]
        if row["lang"] == "ko":
            ko = _normalized_request(point, tail, raw)
        else:
            translation = row.get("translation") or ""
            if point.get("owner") and point.get("due"):
                # The label already carries these. Remove only a matched prefix.
                if engine is None:
                    from terminology import TerminologyEngine
                    engine = TerminologyEngine()
                owner = engine.apply_proper_noun_corrections(
                    point["owner"], "en", log=False, allow_change=preserves_name_facts)
                translation = engine.apply_proper_noun_corrections(
                    translation, "ko", log=False, allow_change=preserves_name_facts)
                prefix = re.escape(owner) + r"(?:께서는|은|는|이|가) +"
                prefix += re.escape(_due_ko(point["due"])) + r"까지 +"
                translation, matched = re.subn("^" + prefix, "", translation)
                if not matched:
                    return
            ko = _accept_translated(translation, point["text"], "line", raw)
        # The accepted Korean line has already been pseudonymized.
        if not ko or korean_mismatch(ko, config.scrub_counterparty_name(point["text"])):
            return
        if re.search(r"\b(below|under)\b", point["text"], re.I) and "미만" not in ko:
            return
        if re.search(r"\b(above|over)\b", point["text"], re.I) and "초과" not in ko:
            return
        point["text_ko"] = ko
    closing["headline_ko"] = "요구 및 요청 사항" if closing["headline"] == "Requirements and requests" else "요구 사항"
    checked = validate_citations(brief, tail, allow_empty=True)
    if checked["topics"] == [closing]:
        return tail, brief


def _bound_chronological_rows(line_map: dict, utterances, *, final_line_id=None, allow_overlap=False) -> list[dict] | None:
    """Order a complete transcript only when every row has one exact audio source."""
    import math

    source_index = {}
    for row in utterances:
        key = _utterance_key(row)
        source_index.setdefault(key, []).append(row)
    ordered = sorted(line_map.items())
    if not ordered:
        return None
    final = ordered[-1][1].get('line_id') if final_line_id is None else final_line_id
    if (type(final) is not int or [row.get('line_id') for _, row in ordered] != list(range(final + 1))
            or [i for i, _ in ordered] != list(range(1, final + 2))):
        return None
    bound = []
    for source_id, entry in ordered:
        # The parser intentionally stores a withheld caption marker separately.
        translation = entry.get('translation') or entry.get('citation_marker') or ''
        key = (entry.get('ts'), entry.get('lang'), entry.get('original'), translation)
        matches = source_index.get(key, [])
        if len(matches) != 1:
            return None
        source = matches[0]
        start, end = source.get('audio_start'), source.get('audio_end')
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end):
            return None
        bound.append(dict(source_id=source_id, entry=entry, start=start, end=end,
                          recovered=source.get('recovered') is True))
    bound.sort(key=lambda row: (row['start'], row['end']))
    if not allow_overlap and any(left['end'] > right['start'] for left, right in zip(bound, bound[1:])):
        return None
    latest = bound[-1]
    # Only verified recovery may append older material behind the actual last turn.
    if any(row['source_id'] > latest['source_id'] and not row['recovered'] for row in bound):
        return None
    return bound


def _source_closing_brief(line_map: dict, utterances, *, final_line_id) -> dict | None:
    """Rescue a validated bilingual closing brief after an empty extraction."""
    candidate = _validated_closing_brief(line_map, final_line_id=final_line_id,
                                         utterances=utterances)
    # Overlapping channels can retain their established contiguous source order.
    # Reordering requires a unique timeline, and neither path may skip a later turn.
    bound = _bound_chronological_rows(line_map, utterances, final_line_id=final_line_id,
                                      allow_overlap=candidate is not None)
    if bound is None:
        return None
    if candidate is None:
        candidates = [{row["source_id"]: row["entry"] for row in bound[-count:]}
                      for count in range(_MAX_POINTS_PER_TOPIC, 2, -1) if len(bound) >= count]
        candidate = _validated_closing_brief(line_map, candidates=candidates)
    if candidate is None:
        return None
    tail, brief = candidate
    if max(bound, key=lambda row: row["end"])["source_id"] not in tail:
        return None
    # The source proves the content, while this fixed title needs no model.
    brief["meeting_title"], brief["meeting_title_ko"] = "Closing items only", "회의 말미 항목만 수록"
    return brief

def _restore_closing_brief(minutes: dict, line_map: dict, *, final_line_id=None, utterances=(), engine=None) -> bool:
    """Keep each independently stated closing requirement in both documents."""
    topics = minutes["topics"]
    if not topics:
        return False
    candidate = _validated_closing_brief(line_map, final_line_id=final_line_id,
                                         utterances=utterances, engine=engine)
    if candidate is None:
        return False
    tail, brief = candidate
    # Do not split a correction spanning earlier discussion or duplicate
    # earlier topics. Keep separately tracked open items and sub-points.
    keep = []
    for topic in topics:
        ids = {i for point in topic["points"] for i in point["source_line_ids"]}
        if ids.isdisjoint(tail):
            keep.append(topic)
        elif (not ids.issubset(tail) or topic.get("open_item_number") is not None
              or any(p.get("sub") for p in topic["points"])):
            return False
    if len(keep) == len(topics):
        return False

    minutes["topics"] = keep + brief["topics"]
    return True


def _paired_closing_korean(minutes: dict, line_map: dict, engine) -> dict[int, str]:
    """Reuse paired source text only for an unchanged validated brief point."""
    candidate = _validated_closing_brief(line_map, engine=engine)
    if candidate is None:
        return {}
    _, brief = candidate
    closing = brief["topics"][0]

    def key(point):
        fields = {k: v for k, v in point.items() if k not in {"text_ko", "who"}}
        # Attribution is rendered separately and is kept on the original point.
        # A leading English definite article carries no Korean fact.
        fields["text"] = _capitalize(re.sub(r"^the ", "", fields.get("text", ""), flags=re.I))
        fields["text"] = re.sub(r"(?<!\.)\.$", "", fields["text"])
        return json.dumps(fields, ensure_ascii=False, sort_keys=True)

    paired = {key(point): point["text_ko"] for point in closing["points"]}
    accepted = {}
    for topic in minutes.get("topics") or []:
        points = topic.get("points") or []
        for point in points:
            if key(point) in paired:
                accepted[id(point)] = paired[key(point)]
        if (points and topic.get("headline") == closing["headline"]
                and all(id(point) in accepted for point in points)):
            accepted[id(topic)] = closing["headline_ko"]
    return accepted


def _separate_cited_requests(minutes: dict, line_map: dict) -> None:
    """A verbatim fact can swallow an adjacent request by citing both rows."""
    changed = re.compile(r"\b(?:cancel\w*|withdraw\w*|instead|correction|do not|don't|disregard)\b"
                         r"|취소|철회|정정|하지 마", re.I)
    last_change = max((i for i, e in line_map.items()
                       if changed.search(f"{e.get('original', '')} {e.get('translation', '')}")), default=0)
    covered = {i for topic in minutes["topics"] for point in topic["points"]
               if point.get("kind") in ("request", "action") for i in point["source_line_ids"]}
    for topic in minutes["topics"]:
        points = topic["points"]
        for index, point in enumerate(points):
            ids = point["source_line_ids"]
            if (len(points) >= _MAX_POINTS_PER_TOPIC or point.get("kind") != "fact"
                    or point.get("sub") or len(ids) != 2 or ids[1] != ids[0] + 1 or ids[0] in covered):
                continue
            first, second = ids
            row, fact = line_map[first], line_map[second]
            if (row.get("lang") != "ko" or fact.get("lang") != "en" or fact.get("unclear")
                    or last_change > first):
                continue
            source = re.sub(r"^the ", "", fact["original"].strip(), flags=re.I)
            if source.casefold() != re.sub(r"^the ", "", point["text"], flags=re.I).casefold():
                continue
            match = re.fullmatch(r"please ([^.!?;\n]+[.!]?)", row.get("translation") or "", re.I)
            if not match:
                continue
            request = dict(kind="request", text=_capitalize(match[1]), who="unknown",
                           source_line_ids=[first], sub=[])
            request["text_ko"] = _normalized_request(request, line_map, {_norm_row(row["original"])})
            if not request["text_ko"]:
                continue
            pair = [request, dict(point, source_line_ids=[second])]
            checked = validate_citations({"topics": [dict(topic, points=pair)]}, line_map, allow_empty=True)
            if checked["topics"] and checked["topics"][0]["points"] == pair:
                points[index:index + 1] = pair
                covered.add(first)


def _recompute_attribution(
    minutes: dict, line_map: dict[int, dict], *, dual: bool, cedarworks_names, mapleworks_names,
    channel_map: dict[str, str] | None,
) -> dict:
    """§5.5: the heuristic always wins; the LLM's own `who` is only a
    cross-check that can downgrade a heuristic hit to "unknown", never
    override it to the other side. `validate_citations` cannot do this
    itself -- it doesn't take the roster/channel context (§5 signature)."""
    for topic in minutes.get("topics", []):
        for point in topic.get("points", []):
            ids = point.get("source_line_ids") or []
            entry = line_map.get(ids[0]) if ids else None
            heuristic = (
                side_of_entry(entry, dual=dual, cedarworks_names=cedarworks_names,
                               mapleworks_names=mapleworks_names, channel_map=channel_map)
                if entry is not None else "unknown"
            )
            if point.get("kind") == "request" and not (cedarworks_names or mapleworks_names):
                # Empty attendee lists promise an unattributed request in both files.
                heuristic = "unknown"
            llm_who = point.get("who")
            if heuristic == "unknown":
                point["who"] = "unknown"
            elif llm_who in ("cedarworks", "mapleworks") and llm_who != heuristic:
                point["who"] = "unknown"  # genuine disagreement -- never guess wrong
            else:
                point["who"] = heuristic
    return minutes


# --------------------------------------------------------------------------
# §5.6 complete two-level rendering
# --------------------------------------------------------------------------

_REQUEST_LABEL = {"cedarworks": "Cedarworks's request", "mapleworks": "MAPLEWORKS's request", "unknown": "Request"}
# 2026-08-07: the same three labels in Korean. Written out rather than sent
# through the translator with the rest of the line, for two reasons. They are
# CHROME -- the document's own vocabulary, not something anyone said in the
# room -- so they must read identically in every minutes document this app
# produces; a machine translation that varies run to run would make two
# minutes of the same programme look like two different templates. And the
# label carries the counterparty pseudonym, which is precisely the token a
# translator is most likely to inflect or transliterate away.
_REQUEST_LABEL_KO = {"cedarworks": "Cedarworks 요청", "mapleworks": "MAPLEWORKS 요청", "unknown": "요청"}


def _point_prefixes(point: dict) -> tuple[str, str]:
    """(english_prefix, korean_prefix) for one point -- the request label, the
    "Agreed :" label for a decision, or nothing. Split from the point's own
    text so the Korean rendering can pair a Korean label with a Korean body
    instead of translating the label."""
    kind = point.get("kind")
    if kind == "decision":
        return "Agreed : ", "합의 사항 : "
    if kind == "action":   # "Action (MAPLEWORKS, Dec 18) :", the owner and date when the sentence stated them
        owner, due = str(point.get("owner") or ""), str(point.get("due") or "")
        english = ", ".join(x for x in (owner, due) if x)
        korean = ", ".join(x for x in (owner, _due_ko(due)) if x)
        return (f"Action ({english}) : " if english else "Action : ",
                f"조치 ({korean}) : " if korean else "조치 : ")
    if kind != "request":
        return "", ""
    who = point.get("who")
    return (f"{_REQUEST_LABEL.get(who, 'Request')} : ",
            f"{_REQUEST_LABEL_KO.get(who, '요청')} : ")


def _point_text(point: dict) -> str:
    return _point_prefixes(point)[0] + point.get("text", "")


def _topic_suffix(topic: dict) -> str:
    number = topic.get("open_item_number")
    return f" (Open item #{number})" if isinstance(number, int) and number > 0 else ""


def _document_lines(minutes: dict) -> list[tuple[int, str, str, str, str]]:
    """Return every validated item as (level, prefixes, EN body, KO body).

    No line budget exists. Completeness is the primary contract, so a
    citation-backed fact is never discarded merely to make the document look
    shorter. Topic headlines are numbered, main points use level 1, and all
    sub-points use level 2.
    """
    lines: list[tuple[int, str, str, str, str]] = []
    rendered_topic = 0
    for topic in minutes.get("topics", []) or []:
        points = [point for point in (topic.get("points") or []) if point]
        if not points:
            continue
        rendered_topic += 1
        suffix = _topic_suffix(topic)
        headline_ko = str(topic.get("headline_ko") or "")
        lines.append((
            0, f"{rendered_topic}. ", f"{rendered_topic}. ",
            str(topic.get("headline") or "") + suffix,
            (headline_ko + suffix) if headline_ko else "",
        ))
        for point in points:
            en_prefix, ko_prefix = _point_prefixes(point)
            lines.append((
                1, en_prefix, ko_prefix,
                str(point.get("text") or ""),
                str(point.get("text_ko") or ""),
            ))
            for sub in point.get("sub", []) or []:
                lines.append((
                    2, "", "", str(sub.get("text") or ""),
                    str(sub.get("text_ko") or ""),
                ))
    return lines


def render_lines(minutes: dict) -> list[tuple[int, str]]:
    """Deterministic complete English agenda as (level, text) pairs."""
    return [(level, en_prefix + body)
            for level, en_prefix, _ko_prefix, body, _ko_body
            in _document_lines(minutes)]


def render_bilingual_lines(minutes: dict, *, langs: str = "en",
                           translator=None) -> list[tuple[int, str, str]]:
    """`render_lines`, plus the Korean each line renders as.

    Returns (indent_level, english, korean); `korean` is "" for langs="en" and
    for any line the en->ko pass could not render, which is what lets the
    writer fall back to English for THAT LINE rather than for the document.
    """
    spec = _document_lines(minutes)
    if langs == "en" or minutes.get("_korean_unavailable"):
        return [(level, en_prefix + body, "")
                for level, en_prefix, _ko, body, _ko_body in spec]
    # Normal production extraction already supplied the Korean report-style
    # twin. Translate only missing legacy fields, keeping direct callers and
    # old stored dicts readable without making a second extraction.
    korean = doc_language.render_korean(
        [body if not ko_body else ""
         for _level, _en, _ko, body, ko_body in spec], translator)
    out: list[tuple[int, str, str]] = []
    for (level, en_prefix, ko_prefix, body, explicit_ko), fallback_ko in zip(spec, korean):
        ko_body = explicit_ko or fallback_ko
        out.append((level, en_prefix + body,
                    (ko_prefix + ko_body) if ko_body else ""))
    return out


# --------------------------------------------------------------------------
# §5.7 the .docx
# --------------------------------------------------------------------------
#
# 2026-08-07: the letter around the agenda -- greeting, dated title, closing
# -- is FIXED chrome, so its Korean is written out here rather than
# translated. Five sentences that never change do not need a model, and a
# model would give a slightly different five sentences every time; a document
# a customer receives on a schedule has to read the same each time.
#
# `ko` therefore produces a genuinely Korean letter and not an English letter
# with Korean bullets in it, which is what a PM who picked KO asked for.
# One plain line at the top of a document built while translation work for the
# session was still outstanding (finalize deferred). Shared with open_items.
DRAFT_LINE_EN = "Draft - some lines were still being translated when this was written."
DRAFT_LINE_KO = "초안 - 이 문서를 작성할 때 일부 문장은 아직 번역 중이었습니다."

# The minutes' own header, shorter and only for the English file, and only when
# lines are truly missing (see `_lines_missing`). open_items keeps the line above.
MINUTES_DRAFT_LINE_EN = "Draft - the latest lines are not included yet."
MINUTES_DRAFT_LINE_KO = "초안 - 최신 내용이 아직 포함되지 않았음."

_CHROME_KO = {
    "closing": "추가 의견이나 요청 사항이 있으시면 알려주시기 바랍니다.",
    "thanks": "감사합니다.",
    "regards": "잘 부탁드립니다.",
}


#
# Every chrome helper returns an (english, korean) PAIR and the writer stacks
# it exactly like a content line -- Korean under English -- rather than
# joining it inline. A .docx has no heading levels here (a title is a bold
# paragraph), so stacking costs nothing structurally and keeps one convention
# across the whole document. The Markdown summary next door stacks its body
# the same way and joins only its `#` title and subtitle inline, for the one
# reason that does not apply here: a `#`-heading that stacks becomes two
# headings.
def _greeting(names: list) -> tuple[str, str]:
    if not names:
        return "Hello all,", "안녕하십니까,"
    return ("Hello " + " & ".join(f"Mr. {n}" for n in names) + ",",
            ", ".join(f"{n} 님" for n in names) + " 안녕하십니까,")


def _title_text(meeting_date: "_datetime.date", meeting_title: str = "",
                meeting_title_ko: str = "") -> tuple[str, str]:
    en = (f"Meeting minutes on {meeting_date.strftime('%b')}. "
          f"{_ordinal(meeting_date.day)} (US time)")
    ko = f"회의록 — {meeting_date.month}월 {meeting_date.day}일 (미국 시간)"
    if meeting_title:
        en += f" — {meeting_title}"
    if meeting_title_ko:
        ko += f" — {meeting_title_ko}"
    return en, ko


def _ordinal(day: int) -> str:
    if 11 <= day % 100 <= 13:
        return f"{day}th"
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"{day}{suffix}"


def _set_run_font(run) -> None:
    from docx.oxml.ns import qn
    run.font.name = "Calibri"
    run.font.size = _pt(11)
    rpr = run._element.get_or_add_rPr()
    r_fonts = rpr.get_or_add_rFonts()
    r_fonts.set(qn("w:eastAsia"), "Apple SD Gothic Neo")


def _pt(points: int):
    from docx.shared import Pt
    return Pt(points)


_GLYPH = {0: "", 1: "• ", 2: "○ "}


def _add_stacked(doc, en: str, ko: str, langs: str, *, level: int | None = None,
                 bold: bool = False, font: bool = False) -> None:
    """One document line, in whichever language(s) were asked for.

    en+ko emits TWO paragraphs, the Korean one indented identically and the
    English one's space-after zeroed so the pair reads as one line with its
    translation under it. A single paragraph with a `<w:br/>` renders the same
    in Word, but python-docx's `.text` -- and several plain-text extractors --
    drop the break and run the two languages together, which would make the
    document unreadable everywhere except Word. Two paragraphs cost one XML
    element and stay correct in every reader.

    A Korean line is skipped entirely when `ko` is empty: an en+ko document
    that could not translate one point shows that point in English rather than
    showing a blank line where the Korean should be.

    `level` None means a CHROME paragraph (the letter around the agenda) -- no
    outline glyph and no `<w:ind>`, exactly as those paragraphs have always
    been written. An int means a CONTENT line, which carries both, including
    the explicit zero indent a topic headline has always carried. `font`
    likewise defaults off so an English-only document is byte-for-byte the
    document it was before this file learned about languages; a KOREAN run
    always gets it, because the east-Asian font is what makes Hangul render as
    Hangul rather than as the reader's fallback face.
    """
    from docx.shared import Inches

    content = level is not None
    # Prefixes are writer-owned (the filled/hollow bullet and numbered topic),
    # while the body was already cleaned at the model parse boundary.
    en = _clean_generated_text(en, strip_outline=False)
    ko = _clean_generated_text(ko, strip_outline=False)
    prefix = _GLYPH.get(level, "") if content else ""
    show_ko = bool(ko) and langs in ("ko", "en+ko")
    show_en = langs != "ko" or not ko

    if show_en:
        para = doc.add_paragraph()
        if content:
            para.paragraph_format.left_indent = Inches(0.25 * level)
        if show_ko:
            para.paragraph_format.space_after = _pt(0)
        run = para.add_run(f"{prefix}{en}")
        if bold:
            run.bold = True
        if font:
            _set_run_font(run)
    if show_ko:
        para = doc.add_paragraph()
        if content:
            para.paragraph_format.left_indent = Inches(0.25 * level)
        # The glyph is repeated so a Korean-only document keeps the same
        # outline shape as its English twin; in en+ko it is repeated too,
        # because a Korean line with no bullet under a bulleted English one
        # reads as a separate, unlabelled remark.
        run = para.add_run(f"{prefix}{ko}")
        if bold:
            run.bold = True
        _set_run_font(run)


_MAPLEWORKS_LATIN = re.compile(r"(?<![A-Za-z])mapleworks(?![A-Za-z])", re.IGNORECASE)


def _mapleworks_korean(strings: list[str]) -> list[str]:
    """Write the company name the way the owner's Korean minutes do: the first
    use in the document as 메이플웍스(MAPLEWORKS), every later use as 메이플웍스."""
    seen = [False]

    def swap(_match):
        if seen[0]:
            return "메이플웍스"
        seen[0] = True
        return "메이플웍스(MAPLEWORKS)"

    return [_MAPLEWORKS_LATIN.sub(swap, text) if text else text for text in strings]


def _normalized_lines(lines) -> list[tuple[int, str, str]]:
    """Accept both `render_lines` 2-tuples and `render_bilingual_lines`
    3-tuples, so a caller that only has English is not forced to pretend."""
    out = []
    for line in lines:
        if len(line) == 2:
            level, en = line
            normalized = 0 if level <= 0 else 1 if level == 1 else 2
            out.append((normalized, en, ""))
        else:
            level, en, ko = line
            normalized = 0 if level <= 0 else 1 if level == 1 else 2
            out.append((normalized, en, ko))
    return out


def write_docx(minutes: dict, lines, out_path: str,
               meeting_date: "_datetime.date", *, langs: str = "en",
               exclusive: bool = False, output=None, _publication=None) -> None:
    from docx import Document

    doc = Document()

    if minutes.get("_draft") and langs == "en":   # never in the bilingual body
        _add_stacked(doc, MINUTES_DRAFT_LINE_EN, MINUTES_DRAFT_LINE_KO, langs)
        doc.add_paragraph("")

    if langs != "en" and minutes.get("_korean_unavailable"):
        _add_stacked(doc, "Korean translation unavailable. The agenda is in English only.",
                     "한국어 번역을 제공할 수 없어 안건을 영어로만 표시합니다.", langs)
        doc.add_paragraph("")

    review = minutes.get("_review_required", 0)
    if review:
        noun = "audio range" if review == 1 else "audio ranges"
        _add_stacked(doc, f"Transcript incomplete. {review} {noun} {'lacks' if review == 1 else 'lack'} verified automatic text. "
                     "Saved human reviews are separate.",
                     f"녹취록이 불완전합니다. 녹음 구간 {review}개는 자동 녹취로 확인되지 않았습니다. "
                     "저장된 사용자 검토는 별도입니다.", langs)
        doc.add_paragraph("")

    untranslated = minutes.get("_untranslated_turns", 0)
    if minutes.get("_untranslated_opening") and untranslated == 1:
        _add_stacked(doc, "Review the opening line in the transcript before sharing. Its translation was unavailable.",
                     "공유 전에 녹취록의 첫 발언을 확인하세요. 해당 발언은 번역되지 않았습니다.", langs)
        doc.add_paragraph("")
    elif untranslated:
        noun = "turn" if untranslated == 1 else "turns"
        _add_stacked(doc, f"Review {untranslated} untranslated {noun} in the transcript before sharing.",
                     f"공유 전에 녹취록에서 번역되지 않은 발언 {untranslated}건을 확인하세요.", langs)
        doc.add_paragraph("")

    uncited = minutes.get("points_dropped_uncited", 0)
    if uncited:
        noun = "point" if uncited == 1 else "points"
        _add_stacked(doc, f"{uncited} {noun} omitted because the transcript could not verify the content.",
                     f"녹취록에서 내용을 확인할 수 없어 {uncited}개 항목을 제외했습니다.", langs)
        doc.add_paragraph("")

    missing = minutes.get("points_dropped_unpaired", 0)
    if missing:
        noun = "point" if missing == 1 else "points"
        _add_stacked(doc, f"{missing} {noun} omitted because Korean translation was unavailable.",
                     f"한국어 번역이 없어 {missing}개 항목을 제외했습니다.", langs)
        doc.add_paragraph("")

    title_en, title_ko = _title_text(
        meeting_date, str(minutes.get("meeting_title") or ""),
        str(minutes.get("meeting_title_ko") or ""))
    content = _normalized_lines(lines)
    # House style: "메이플웍스(MAPLEWORKS)" at its first use in the document, "메이플웍스" after.
    first_use = _mapleworks_korean([title_ko, *(ko for _l, _e, ko in content)])
    title_ko = first_use[0]
    content = [(level, en, ko) for (level, en, _old), ko
               in zip(content, first_use[1:])]

    _add_stacked(doc, title_en, title_ko, langs, bold=True, font=True)
    doc.add_paragraph("")

    greeting_en, greeting_ko = _greeting(minutes.get("_greeting_names") or [])
    _add_stacked(doc, greeting_en, greeting_ko, langs)
    doc.add_paragraph("")

    for level, en, ko in content:
        _add_stacked(doc, en, ko, langs, level=level, bold=(level == 0),
                     font=True)

    doc.add_paragraph("")
    _add_stacked(doc, "If any additional comment or request, please let me know soon.",
                 _CHROME_KO["closing"], langs)
    doc.add_paragraph("")
    _add_stacked(doc, "Thank you.", _CHROME_KO["thanks"], langs)
    doc.add_paragraph("")
    _add_stacked(doc, "Kind regards,", _CHROME_KO["regards"], langs)

    if output is not None:
        # Candidate lease owns opening, per-mutation admission, fsync and
        # publication. Never introduce an unregistered renderer temporary.
        from bounded_binary_output import BoundedBinaryOutput
        if not isinstance(output, BoundedBinaryOutput):
            raise ValueError("bounded borrowed minutes output required")
        doc.save(output)
        output.flush()
        return

    from atomic_publication import write_atomic
    if _publication is None:
        write_atomic(out_path, doc.save, exclusive=exclusive)
    else:
        _publication.write_reserved(os.path.basename(out_path), doc.save)


# --------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------

_SLUG_RE = re.compile(r"[^0-9A-Za-z가-힣]+")


def _slugify(title: str, session_id: str) -> str:
    slug = _SLUG_RE.sub("-", title.lower()).strip("-")[:60]
    return slug or f"meeting-{session_id}"


def _meeting_date(session_dir: str) -> _datetime.date:
    """session.json created_at (UTC ISO) -> LOCAL date (§3, §5.7). Falls
    back to a legacy recordings/ dirname's YYYY-MM-DD prefix, then today."""
    session_json = os.path.join(session_dir, "session.json")
    try:
        with open(session_json, encoding="utf-8") as f:
            state = json.load(f)
        created_at = state.get("created_at")
        if created_at:
            dt = _datetime.datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            return dt.astimezone().date()
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass
    dirname = os.path.basename(os.path.normpath(session_dir))
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", dirname)
    if m:
        return _datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    return _datetime.datetime.now().date()


def meeting_date_from_authority(created_at: object, session_id: str) -> _datetime.date:
    """Derive the date without reopening mutable session paths or wall clock."""
    if isinstance(created_at, str) and created_at:
        try:
            return _datetime.datetime.fromisoformat(
                created_at.replace("Z", "+00:00")).astimezone().date()
        except ValueError:
            pass
    match = re.match(r"^(\d{4})-(\d{2})-(\d{2})", session_id)
    if match:
        return _datetime.date(*(int(value) for value in match.groups()))
    raise RuntimeError("minutes meeting date authority is unavailable")


def _copy_atomic(source: str, destination: str) -> None:
    """Copy a finished external document into the canonical session slot."""
    from atomic_publication import write_atomic
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(source, flags)
    with os.fdopen(descriptor, "rb") as input_file:
        if not stat.S_ISREG(os.fstat(input_file.fileno()).st_mode):
            raise OSError("minutes source is not a regular file")
        write_atomic(destination, lambda output: shutil.copyfileobj(input_file, output))


def _unchanged_drafts(targets, originals, *, english_backup=None):
    for index, (target, original) in enumerate(zip(targets, originals, strict=True)):
        for path in (target, original):
            if not path.is_file() or path.is_symlink():
                return False
        if target.stat().st_size != original.stat().st_size:
            return False
        with target.open("rb") as draft, original.open("rb") as saved:
            while chunk := saved.read(65536):
                if draft.read(len(chunk)) != chunk:
                    return False
                if index == 0 and english_backup is not None:
                    if len(english_backup) + len(chunk) > 64 * 1024 * 1024:
                        raise OSError("minutes draft exceeds publication bound")
                    english_backup.extend(chunk)
            if draft.read(1):
                return False
    return True


def _write_minutes_packet(minutes: dict, english_lines, bilingual_lines,
                          docx_path: str, bilingual_docx_path: str,
                          meeting_date: "_datetime.date", *, publication=None,
                          draft_originals=None) -> None:
    """Stage both required documents before publishing either one.

    The output paths were selected as new unique names. If rendering the
    second document fails, publishing the first would leave an English-only
    packet while the job reports failure. Both staged files must exist before
    either final path is promoted, and any partial promotion is removed.
    """
    replace = draft_originals is not None
    english_stage = docx_path + ".packet-stage"
    bilingual_stage = bilingual_docx_path + ".packet-stage"
    staged = (english_stage, bilingual_stage)
    from atomic_publication import PublicationDirectory
    publication = publication or PublicationDirectory(os.path.dirname(docx_path))
    with publication as directory:
        try:
            # The renderer borrows the opened file, not a /dev/fd path.
            write_docx(minutes, english_lines, english_stage,
                       meeting_date, langs="en", _publication=directory)
            write_docx(minutes, bilingual_lines, bilingual_stage,
                       meeting_date, langs="en+ko", _publication=directory)
            english_owner = None
            if replace:
                english_backup = bytearray()
                if not _unchanged_drafts(
                    (Path(docx_path), Path(bilingual_docx_path)), draft_originals,
                    english_backup=english_backup,
                ):
                    raise PermissionError("minutes draft changed during rendering")
                english_owner = external_artifacts._ownership_snapshot_if_present(english_stage)
                if not english_owner:
                    raise PermissionError("minutes replacement unavailable")
            # `replace` swaps a draft packet for its final one: each promote is
            # an atomic rename over the old name, so a reader that already has
            # the draft open keeps a complete file and never sees a half-write.
            directory.promote(os.path.basename(english_stage), os.path.basename(docx_path), exclusive=not replace)
            try:
                directory.promote(os.path.basename(bilingual_stage), os.path.basename(bilingual_docx_path), exclusive=not replace)
            except OSError:
                # If the second rename was refused, keep a retry on the same
                # draft names. Never roll back a file edited after promotion.
                if english_owner and Path(bilingual_stage).is_file():
                    def restore_draft(output):
                        output.write(english_backup)
                        if not external_artifacts.verify_owned_path(docx_path, english_owner):
                            raise PermissionError("minutes changed during rollback")

                    directory.write(os.path.basename(docx_path), restore_draft)
                raise
        except Exception:
            # Never delete a published name that replace mode may already own.
            for path in (*staged, *(() if replace else (docx_path, bilingual_docx_path))):
                directory.remove(os.path.basename(path))
            raise


def _greeting_names_from_entries(entries: list[dict], roster) -> list[str]:
    """Customer first names in transcript order, only when roster-confirmed."""
    names: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        speaker = str(entry.get("speaker") or "").strip()
        if not speaker or not _roster_hit(speaker, roster):
            continue
        words = [word.strip(".,:;()[]{}") for word in speaker.split()]
        words = [word for word in words
                 if word and word.casefold() not in {"mr", "mr.", "ms", "ms."}]
        if not words or words[0].casefold() == "speaker":
            # A generic diarization label is not a customer name even if an
            # over-broad roster entry happened to match it.
            continue
        first_name = words[0]
        key = first_name.casefold()
        if key not in seen:
            names.append(first_name)
            seen.add(key)
    return names


def _bilingual_complete(minutes: dict) -> bool:
    return bool(minutes.get("topics")) and _has_hangul(minutes.get("meeting_title_ko")) and all(
        topic.get("points") and _has_hangul(topic.get("headline_ko"))
        and all(
            _has_hangul(point.get("text_ko"))
            and all(_has_hangul(sub.get("text_ko"))
                    for sub in (point.get("sub") or []))
            for point in (topic.get("points") or [])
        )
        for topic in (minutes.get("topics") or [])
    )


def _lines_missing(entries: list[dict], rolling, draft: bool) -> bool:
    """True when the minutes lack lines that exist: a first version built while
    rows were still waiting for their chunk, or a Korean row with no English
    translation yet. A draft that holds everything said so far carries no header."""
    if rolling is not None and draft:
        return rolling.unprocessed_rows() > 0
    return any(
        e.get("lang") == "ko" and str(e.get("original") or "").strip()
        and not str(e.get("translation") or "").strip() and not e.get("unclear")
        for e in entries)


def compute_minutes_snapshot(
    transcript_text: str,
    *,
    utterances_text: str = "",
    meeting_date: _datetime.date,
    client=None,
    cedarworks_names: frozenset[str] | None = None,
    mapleworks_names: frozenset[str] | None = None,
    partial: bool = False,
    rolling=None,
    draft: bool = False,
) -> dict:
    """Perform the expensive minutes computation from immutable inputs.

    `draft` (Stop's first version) builds from `rolling` alone, with no model
    call at all; without usable rolling state it returns a skipped result.

    `rolling` is a rolling_minutes.RollingMinutes loaded from the session: the
    bullets already extracted during the meeting are used as they are and only
    what the transcript holds beyond them is extracted. If it cannot be used
    (None result, incomplete Korean) the full path below runs unchanged.

    `partial` marks a draft built while finalize was still outstanding: the
    rendered documents open with the draft line and the status says so. It
    never changes the model calls.

    This phase intentionally has no session path: the isolated post-job can
    release its purge fence for every model call without permitting a deleted
    meeting to be recreated.  Publication consumes the returned value only
    after the caller has revalidated and re-admitted the exact snapshots.
    """
    if cedarworks_names is None and mapleworks_names is None:
        cedarworks_names, mapleworks_names = config.minutes_rosters()
    entries = summarize.parse_transcript_text(transcript_text, citation_markers=True)
    summarize.mark_unclear_entries(entries, utterances_text)
    # A first version at Stop is assembled from the rolling state's own rows:
    # what the transcript file holds at that moment does not gate it.
    from_state = draft and rolling is not None
    if len(entries) < 3 and not from_state:
        return {
            "result": {
                "status": "skipped", "reason": "transcript_too_short",
                **({"partial": True} if partial else {}),
            },
            "meeting_date": meeting_date,
        }

    channel_map = channel_by_text_snapshot(utterances_text)
    channels_seen = set()
    utterances = []
    for raw in utterances_text.splitlines():
        try:
            row = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(row, dict):
            utterances.append(row)
            if row.get("channel"):
                channels_seen.add(row["channel"])
    dual = {"system", "mic"} <= channels_seen

    source, line_map = build_minutes_source(entries)
    if len(line_map) < 3 and not from_state:  # too few clear rows left to write minutes from
        return {
            "result": {
                "status": "skipped", "reason": "transcript_too_short",
                **({"partial": True} if partial else {}),
            },
            "meeting_date": meeting_date,
        }
    self_consistency = False
    minutes = None
    if draft and rolling is None:
        return {"result": {"status": "skipped", "reason": "no_rolling_state", "partial": True},
                "meeting_date": meeting_date}
    if rolling is not None:
        built = rolling.minutes_for(
            entries, utterances_text, client=client, draft=draft,
            closing_source=(line_map, entries[-1]["line_id"], utterances)
            if not partial and not draft else None)
        if draft and built is None:
            return {"result": {"status": "skipped", "reason": "no_rolling_state", "partial": True},
                    "meeting_date": meeting_date}
        if built is not None:
            rolled, rolled_map = built
            rolled = _recompute_attribution(
                rolled, rolled_map, dual=dual, cedarworks_names=cedarworks_names,
                mapleworks_names=mapleworks_names, channel_map=channel_map,
            )
            if draft and not (_bilingual_complete(rolled) or rolled.get("_korean_unavailable")):
                _leave_out_unpaired(rolled)   # a first version never waits for a model
            if _bilingual_complete(rolled) or rolled.get("_korean_unavailable"):
                minutes, line_map = rolled, rolled_map
            else:
                print("[minutes] rolling state has incomplete Korean; full extraction",
                      flush=True)
    source_brief = False
    if minutes is None:
        if len(entries) == len(line_map):
            # A retired opening line stays in the transcript. Keep the
            # remaining standalone statements at their original citation IDs.
            if (not partial and entries[0]["lang"] == "ko" and entries[0].get("citation_marker")):
                minutes = _brief_minutes({i: row for i, row in line_map.items() if i != 1})
                if minutes:
                    minutes["_untranslated_opening"] = True
            else:
                minutes = _brief_minutes(line_map)
        if minutes is None:
            minutes = extract_minutes(source, line_map, client=client)
        if _no_meeting_items(minutes) and not partial and not draft and entries:
            brief = _source_closing_brief(line_map, utterances, final_line_id=entries[-1]["line_id"])
            if brief is not None:
                minutes, source_brief = brief, True
        if _no_meeting_items(minutes):
            return {"result": {"status": "skipped", "reason": "no_meeting_items",
                               **({"partial": True} if partial else {})},
                    "meeting_date": meeting_date}
        minutes = _recompute_attribution(
            minutes, line_map, dual=dual, cedarworks_names=cedarworks_names,
            mapleworks_names=mapleworks_names, channel_map=channel_map,
        )

        # Korean twins come from the finished English lines in one batched call.
        if not source_brief:
            minutes = add_korean_twins(minutes, line_map, client=client)

    from terminology import TerminologyEngine
    engine = TerminologyEngine()
    if not partial and not draft and entries:
        _restore_closing_brief(minutes, line_map, final_line_id=entries[-1]["line_id"],
                               utterances=utterances, engine=engine)
    _separate_cited_requests(minutes, line_map)
    # Both rolling drafts and full extraction can reintroduce a misheard name.
    # Apply the same approved rules as final captions and dictation to the
    # derived document only. Keep the transcript and citation map untouched.
    for holder, en_key, ko_key, _ in _korean_targets(minutes):
        for key, lang in ((en_key, "en"), (ko_key, "ko"), ("owner", "en")):
            if holder.get(key):
                corrected = engine.apply_proper_noun_corrections(
                    holder[key], lang, log=False, allow_change=preserves_name_facts)
                # Source-backed repairs also feed the canonical extraction.
                # Apply the same pseudonym policy before either output is built.
                holder[key] = config.scrub_counterparty_name(corrected)

    # Grouping and translation can introduce a new measurement in a heading.
    # Keep the cited points and replace only the unsupported label.
    meeting_values = set()
    for topic in minutes["topics"]:
        values = set()
        for point in topic["points"]:
            values.update(_measurements(point["text"]))
            for sub in point.get("sub") or []:
                values.update(_measurements(sub["text"]))
        meeting_values.update(values)
        if not _grounded_pair(topic["headline"], topic.get("headline_ko"), values):
            topic.update(headline="Discussion", headline_ko="논의 사항")
    if not _grounded_pair(minutes["meeting_title"], minutes.get("meeting_title_ko"), meeting_values):
        minutes.update(meeting_title="Meeting", meeting_title_ko="회의")

    greeting_names = _greeting_names_from_entries(entries, cedarworks_names)
    minutes["_greeting_names"] = greeting_names
    minutes["_untranslated_turns"] = sum(bool(e.get("citation_marker")) for e in entries)
    if partial and _lines_missing(entries, rolling, draft):
        minutes["_draft"] = True

    bilingual_fields_complete = _bilingual_complete(minutes)
    if not bilingual_fields_complete and not minutes.get("_korean_unavailable"):
        raise RuntimeError("minutes extraction did not produce complete EN+KO line pairs")

    # Minutes are a fixed two-deliverable packet, independent of the general
    # document-language setting: customer-facing English plus the same
    # extraction line-paired with Korean for internal review.
    english_lines = render_bilingual_lines(minutes, langs="en")
    bilingual_lines = render_bilingual_lines(minutes, langs="en+ko")
    return {
        "minutes": minutes,
        "english_lines": english_lines,
        "bilingual_lines": bilingual_lines,
        "meeting_date": meeting_date,
        "bilingual_fields_complete": bilingual_fields_complete,
        "self_consistency": self_consistency,
        "partial": partial,
    }


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _bounded_artifact_text(value: object, field: str, budget: list[int]) -> str:
    if not isinstance(value, str):
        raise RuntimeError(f"minutes extraction {field} is not text")
    encoded = value.encode("utf-8")
    budget[0] += len(encoded)
    if budget[0] > _MINUTES_EXTRACTION_MAX_TEXT_BYTES:
        raise RuntimeError("minutes extraction text exceeds authority bound")
    return value


def _text_with_owner(point: dict) -> str:
    """The point's text for meeting memory: an action's owner and due date are
    shown in the document's label, so they are written back into the stored
    sentence (the artifact carries no label)."""
    text = point.get("text")
    owner, due = point.get("owner"), point.get("due")
    if point.get("kind") != "action" or not isinstance(text, str) or not (owner or due):
        return text
    return (f"{owner}: " if owner else "") + text.rstrip(".") + (f" (due {due})" if due else "") + "."


def _canonical_minutes_payload(minutes: dict) -> dict:
    """Return the citation-bearing, validated extraction and nothing private.

    Rendering-only fields (for example ``_greeting_names``) are deliberately
    excluded.  Meeting memory can therefore consume the exact semantic
    extraction without inheriting presentation state or re-running a model.
    """
    english_only = bool(minutes.get("_korean_unavailable"))
    if not _valid_minutes_shape(minutes, require_ko=not english_only):
        raise RuntimeError("minutes extraction is not valid at publication")
    topics = minutes.get("topics") or []
    if len(topics) > _MINUTES_EXTRACTION_MAX_TOPICS:
        raise RuntimeError("minutes extraction topic count exceeds authority bound")
    budget = [0]
    total_points = 0
    total_subpoints = 0
    canonical_topics = []
    for topic in topics:
        canonical_topic = {
            "headline": _bounded_artifact_text(
                topic.get("headline"), "headline", budget),
            "headline_ko": _bounded_artifact_text(
                topic.get("headline_ko") or "", "headline_ko", budget),
            "points": [],
        }
        if "open_item_number" in topic:
            number = topic["open_item_number"]
            ids = topic.get("open_item_source_line_ids")
            if (not isinstance(number, int) or isinstance(number, bool)
                    or not isinstance(ids, list)
                    or any(not isinstance(item, int) or isinstance(item, bool)
                           for item in ids)):
                raise RuntimeError("minutes extraction open-item citation is invalid")
            canonical_topic["open_item_number"] = number
            canonical_topic["open_item_source_line_ids"] = list(ids)
        for point in topic.get("points") or []:
            total_points += 1
            if total_points > _MINUTES_EXTRACTION_MAX_POINTS:
                raise RuntimeError(
                    "minutes extraction point count exceeds authority bound")
            ids = point.get("source_line_ids")
            if (not isinstance(ids, list) or not ids
                    or any(not isinstance(item, int) or isinstance(item, bool)
                           for item in ids)):
                raise RuntimeError("minutes extraction point citation is invalid")
            canonical_point = {
                "text": _bounded_artifact_text(_text_with_owner(point), "text", budget),
                "text_ko": _bounded_artifact_text(
                    point.get("text_ko") or "", "text_ko", budget),
                "kind": point.get("kind"),
                "who": point.get("who"),
                "source_line_ids": list(ids),
                "sub": [],
            }
            for sub in point.get("sub") or []:
                total_subpoints += 1
                if total_subpoints > _MINUTES_EXTRACTION_MAX_SUBPOINTS:
                    raise RuntimeError(
                        "minutes extraction sub-point count exceeds authority bound")
                canonical_point["sub"].append({
                    "text": _bounded_artifact_text(
                        sub.get("text"), "sub.text", budget),
                    "text_ko": _bounded_artifact_text(
                        sub.get("text_ko") or "", "sub.text_ko", budget),
                    "kind": sub.get("kind"),
                })
            canonical_topic["points"].append(canonical_point)
        canonical_topics.append(canonical_topic)
    return {
        "meeting_title": _bounded_artifact_text(
            minutes.get("meeting_title"), "meeting_title", budget),
        "meeting_title_ko": _bounded_artifact_text(
            minutes.get("meeting_title_ko") or "", "meeting_title_ko", budget),
        "topics": canonical_topics,
    }


def _minutes_extraction_document(
    minutes: dict,
    *,
    authority: dict,
    meeting_date: _datetime.date,
) -> tuple[dict, bytes, str]:
    session_id = authority.get("session_id")
    source_name = authority.get("transcript_filename")
    source_digest = authority.get("transcript_sha256")
    utterances_digest = authority.get("utterances_sha256")
    created_at = authority.get("created_at")
    if (not isinstance(session_id, str) or not session_id or len(session_id) > 255
            or any(ord(char) < 32 for char in session_id)):
        raise RuntimeError("minutes extraction session identity is invalid")
    from full_retranscribe import FULL_TRANSCRIPT_NAME

    if source_name not in {"transcript.txt", "transcript_archive.txt", FULL_TRANSCRIPT_NAME}:
        raise RuntimeError("minutes extraction transcript filename is invalid")
    digest_pattern = re.compile(r"^[0-9a-f]{64}$")
    if not isinstance(source_digest, str) or not digest_pattern.fullmatch(source_digest):
        raise RuntimeError("minutes extraction transcript digest is invalid")
    if utterances_digest is not None and (
        not isinstance(utterances_digest, str)
        or not digest_pattern.fullmatch(utterances_digest)
    ):
        raise RuntimeError("minutes extraction utterances digest is invalid")
    if (not isinstance(created_at, str) or not created_at
            or len(created_at.encode("utf-8")) > 128
            or any(ord(char) < 32 for char in created_at)):
        raise RuntimeError("minutes extraction created_at is invalid")

    model_digest = (
        authority.get("model_digest")
        or get_startup_context().models.llm_digest or "unknown"
    )
    if (len(model_digest.encode("utf-8")) > 256
            or any(ord(char) < 32 for char in model_digest)):
        raise RuntimeError("minutes extraction model digest is invalid")
    model_identity = str(authority.get("model") or MINUTES_MODEL)
    if (not model_identity or len(model_identity.encode("utf-8")) > 512
            or any(ord(char) < 32 for char in model_identity)):
        raise RuntimeError("minutes extraction model identity is invalid")

    payload = _canonical_minutes_payload(minutes)
    payload_bytes = _canonical_json_bytes(payload)
    document = {
        "schema": _MINUTES_EXTRACTION_SCHEMA,
        "session_id": session_id,
        "source": {
            "transcript": {"filename": source_name, "sha256": source_digest},
            "utterances": (
                {"filename": "utterances.jsonl", "sha256": utterances_digest}
                if utterances_digest is not None else None
            ),
        },
        "created_at": created_at,
        "meeting_date": meeting_date.isoformat(),
        "model": {"identity": model_identity, "digest": model_digest},
        "digests": {
            "prompt_sha256": _minutes_prompt_digest(),
            "schema_sha256": minutes_resources.schema_digest(),
            "policy_sha256": minutes_resources.policy_digest(),
        },
        "minutes": payload,
        "payload_sha256": hashlib.sha256(payload_bytes).hexdigest(),
    }
    encoded = _canonical_json_bytes(document)
    if len(encoded) > _MINUTES_EXTRACTION_MAX_BYTES:
        raise RuntimeError("minutes extraction authority artifact exceeds size bound")
    return document, encoded, hashlib.sha256(encoded).hexdigest()


def _read_private_regular(path: str, *, limit: int) -> bytes | None:
    flags = (os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
             | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        return None
    except OSError:
        return None
    try:
        before = os.fstat(descriptor)
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                or before.st_uid != os.geteuid()
                or stat.S_IMODE(before.st_mode) != 0o600
                or before.st_size > limit):
            return None
        chunks = []
        total = 0
        while chunk := os.read(descriptor, min(64 * 1024, limit + 1 - total)):
            total += len(chunk)
            if total > limit:
                return None
            chunks.append(chunk)
        after = os.fstat(descriptor)
        def identity(item):
            return (
                item.st_dev, item.st_ino, item.st_mode, item.st_size,
                item.st_mtime_ns, item.st_ctime_ns, item.st_nlink, item.st_uid,
            )
        if identity(before) != identity(after) or total != after.st_size:
            return None
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _unlink_minutes_member(session_dir: str, name: str) -> None:
    path = os.path.join(session_dir, name)
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(metadata.st_mode):
        raise RuntimeError(f"minutes publication member {name} is an unsafe directory")
    os.unlink(path)


def _read_minutes_status_raw(session_dir: str) -> dict | None:
    raw = _read_private_regular(
        os.path.join(session_dir, "minutes.json"), limit=4 * 1024 * 1024)
    if raw is None:
        return None
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return None
    return value if isinstance(value, dict) else None






def _read_minutes_status(session_dir: str) -> dict | None:
    return _read_minutes_status_raw(session_dir)


def _artifact_matches_authority(document: dict, authority: dict) -> bool:
    source = document.get("source") if isinstance(document, dict) else None
    transcript = source.get("transcript") if isinstance(source, dict) else None
    utterances = source.get("utterances") if isinstance(source, dict) else None
    expected_utterances = authority.get("utterances_sha256")
    expected_prompt = _minutes_prompt_digest()
    expected_schema = minutes_resources.schema_digest()
    expected_policy = minutes_resources.policy_digest()
    digests = document.get("digests")
    model = document.get("model")
    payload = document.get("minutes")
    if not isinstance(payload, dict):
        return False
    try:
        payload_digest = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
    except (TypeError, ValueError, RecursionError):
        return False
    return (
        document.get("schema") == _MINUTES_EXTRACTION_SCHEMA
        and document.get("session_id") == authority.get("session_id")
        and document.get("created_at") == authority.get("created_at")
        and isinstance(transcript, dict)
        and transcript.get("filename") == authority.get("transcript_filename")
        and transcript.get("sha256") == authority.get("transcript_sha256")
        and (
            (expected_utterances is None and utterances is None)
            or (
                isinstance(utterances, dict)
                and utterances.get("filename") == "utterances.jsonl"
                and utterances.get("sha256") == expected_utterances
            )
        )
        and isinstance(model, dict)
        and model.get("identity") == (authority.get("model") or MINUTES_MODEL)
        and model.get("digest") == (
            authority.get("model_digest")
            or get_startup_context().models.llm_digest or "unknown"
        )
        and isinstance(digests, dict)
        and digests.get("prompt_sha256") == expected_prompt
        and digests.get("schema_sha256") == expected_schema
        and digests.get("policy_sha256") == expected_policy
        and document.get("payload_sha256") == payload_digest
    )


def recover_committed_minutes(session_dir: str, authority: dict) -> dict | None:
    """Return an exact durable commit, or retire any stale/partial authority.

    The hidden intent makes a crash between the two root-file renames visibly
    uncommitted.  On restart an exact artifact/status pair converges by
    removing the intent; every other partial generation is removed before
    inference can fail or a non-complete status can be written.
    """
    artifact_path = os.path.join(session_dir, MINUTES_EXTRACTION_ARTIFACT)
    raw = _read_private_regular(artifact_path, limit=_MINUTES_EXTRACTION_MAX_BYTES)
    document = None
    if raw is not None:
        try:
            candidate = json.loads(raw.decode("utf-8"))
            if isinstance(candidate, dict):
                document = candidate
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            pass
    digest = hashlib.sha256(raw).hexdigest() if raw is not None else None
    status = _read_minutes_status(session_dir)
    committed = (
        document is not None
        and _artifact_matches_authority(document, authority)
        and isinstance(status, dict)
        and status.get("status") == "complete"
        and status.get("extraction_artifact") == MINUTES_EXTRACTION_ARTIFACT
        and status.get("extraction_artifact_sha256") == digest
        # A draft is never an answer for the final regeneration, even when
        # finalize left the transcript bytes unchanged.
        and (status.get("partial") is True) == (authority.get("partial") is True)
        and status.get("review_required", 0) == authority.get("review_required", 0)
    )
    if committed:
        try:
            verified = verify_minutes_publication(session_dir)
        except (OSError, RuntimeError, ValueError):
            committed = False
        else:
            _unlink_minutes_member(session_dir, MINUTES_EXTRACTION_INTENT)
            _fsync_directory(session_dir)
            return verified

    _unlink_minutes_member(session_dir, MINUTES_EXTRACTION_INTENT)
    _unlink_minutes_member(session_dir, MINUTES_EXTRACTION_ARTIFACT)
    if isinstance(status, dict) and (
        status.get("extraction_artifact") == MINUTES_EXTRACTION_ARTIFACT
        or status.get("status") == "complete"
    ):
        _unlink_minutes_member(session_dir, "minutes.json")
    _fsync_directory(session_dir)
    return None


def retire_minutes_authority(session_dir: str) -> None:
    """Remove any trusted/partial authority before a non-complete outcome."""
    _unlink_minutes_member(session_dir, MINUTES_EXTRACTION_INTENT)
    _unlink_minutes_member(session_dir, MINUTES_EXTRACTION_ARTIFACT)
    status = _read_minutes_status(session_dir)
    if isinstance(status, dict) and (
        status.get("extraction_artifact") == MINUTES_EXTRACTION_ARTIFACT
        or status.get("status") == "complete"
    ):
        _unlink_minutes_member(session_dir, "minutes.json")
    _fsync_directory(session_dir)


def _write_publication_intent(session_dir: str, authority: dict, digest: str) -> None:
    intent = _canonical_json_bytes({
        "schema": 1,
        "session_id": authority["session_id"],
        "artifact": MINUTES_EXTRACTION_ARTIFACT,
        "artifact_sha256": digest,
    })
    _atomic_private_bytes(
        session_dir, MINUTES_EXTRACTION_INTENT, intent, prefix=".minutes-intent.")


def _atomic_private_bytes(
    session_dir: str, name: str, content: bytes, *, prefix: str,
) -> None:
    if os.name == "nt":
        # The Windows shim creates a protected owner-only DACL atomically.
        # stdlib mkstemp inherits the directory's DACL and fchmod cannot fix it.
        temporary = os.path.join(session_dir, f"{prefix}{secrets.token_hex(16)}.tmp")
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
        descriptor = os.open(temporary, flags, 0o600)
    else:
        descriptor, temporary = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=session_dir)
    replaced = False
    try:
        try:
            with os.fdopen(descriptor, "wb", closefd=False) as output:
                if os.name == "nt":
                    from windows_session_output import require_private

                    require_private(descriptor)
                else:
                    os.fchmod(descriptor, 0o600)
                output.write(content)
                output.flush()
                os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(temporary, os.path.join(session_dir, name))
        replaced = True
        _fsync_directory(session_dir)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        if replaced:
            try:
                os.unlink(os.path.join(session_dir, name))
            except FileNotFoundError:
                pass
        raise




def _minutes_prompt_digest() -> str:
    return minutes_resources.prompt_digest()


def _validate_docx_bytes(raw: bytes) -> None:
    required = {"[Content_Types].xml", "_rels/.rels", "word/document.xml"}
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            infos = archive.infolist()
            names = [item.filename for item in infos]
            if (len(infos) > 2048 or len(names) != len(set(names))
                    or not required <= set(names)):
                raise RuntimeError("minutes DOCX member set is invalid")
            total_compressed = 0
            total_uncompressed = 0
            for item in infos:
                name = item.filename
                segments = name.replace("\\", "/").split("/")
                if (not name or name.startswith(("/", "\\")) or "\\" in name
                        or ".." in segments or any(
                            ord(character) < 32 for character in name)
                        or item.flag_bits & 0x1):
                    raise RuntimeError("minutes DOCX contains an unsafe member")
                total_compressed += item.compress_size
                total_uncompressed += item.file_size
                if item.file_size > 32 * 1024 * 1024:
                    raise RuntimeError("minutes DOCX member exceeds size bound")
            if (total_compressed > 64 * 1024 * 1024
                    or total_uncompressed > 128 * 1024 * 1024
                    or total_uncompressed > max(total_compressed, 1) * 200):
                raise RuntimeError("minutes DOCX archive exceeds expansion bound")
            for name in required:
                xml = archive.read(name)
                upper = xml.upper()
                if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
                    raise RuntimeError("minutes DOCX XML declares external entities")
                _element_tree.fromstring(xml)
    except (zipfile.BadZipFile, KeyError, _element_tree.ParseError) as exc:
        raise RuntimeError("minutes DOCX is invalid") from exc


def verify_minutes_publication(session_dir: str, *, expected_status: dict | None = None) -> dict:
    status = _read_minutes_status_raw(session_dir)
    if not isinstance(status, dict) or status.get("status") != "complete":
        raise RuntimeError("minutes committed status is unavailable")
    if expected_status is not None and status != expected_status:
        raise RuntimeError("minutes committed status is not exact")
    for name, key in (("minutes.docx", "canonical_docx_sha256"),
                      ("minutes-bilingual.docx", "canonical_bilingual_docx_sha256"),
                      (status.get("docx_path"), "canonical_docx_sha256"),
                      (status.get("bilingual_docx_path"), "canonical_bilingual_docx_sha256")):
        if not isinstance(name, str):
            raise RuntimeError("minutes document path is unavailable")
        raw = _read_private_regular(os.path.join(session_dir, name), limit=64 * 1024 * 1024)
        if raw is None or hashlib.sha256(raw).hexdigest() != status.get(key):
            raise RuntimeError("minutes committed document is not exact")
        _validate_docx_bytes(raw)
    _load_verified_minutes_artifact_bytes(session_dir, status=status)
    return status








def load_verified_minutes_artifact(
    session_dir: str, *, status: dict | None = None, authority: dict | None = None,
) -> dict:
    return _load_verified_minutes_artifact_bytes(session_dir, status=status, authority=authority)


def _load_verified_minutes_artifact_bytes(
    session_dir: str, *, status: dict | None = None, authority: dict | None = None,
) -> dict:
    status = status or _read_minutes_status_raw(session_dir)
    if not isinstance(status, dict) or status.get("status") != "complete":
        raise RuntimeError("minutes status is not committed")
    raw = _read_private_regular(
        os.path.join(session_dir, MINUTES_EXTRACTION_ARTIFACT),
        limit=_MINUTES_EXTRACTION_MAX_BYTES)
    if raw is None:
        raise RuntimeError("minutes extraction artifact is unsafe")
    digest = hashlib.sha256(raw).hexdigest()
    if (status.get("extraction_artifact") != MINUTES_EXTRACTION_ARTIFACT
            or status.get("extraction_artifact_sha256") != digest):
        raise RuntimeError("minutes extraction status binding is invalid")
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise RuntimeError("minutes extraction artifact is corrupt") from exc
    if not isinstance(document, dict) or _canonical_json_bytes(document) != raw:
        raise RuntimeError("minutes extraction artifact is non-canonical")
    payload = document.get("minutes")
    if (not isinstance(payload, dict)
            or document.get("payload_sha256") != hashlib.sha256(
                _canonical_json_bytes(payload)).hexdigest()
            or document.get("schema") != 1):
        raise RuntimeError("minutes extraction payload binding is invalid")
    _canonical_minutes_payload(payload)
    if authority is not None and not _artifact_matches_authority(
        document, authority):
        raise RuntimeError("minutes extraction source authority is stale")
    return document


def minutes_generation_prepared(session_dir: str) -> bool:
    return False


def quarantine_minutes_publication(session_dir: str) -> str | None:
    return None


def cleanup_completed_minutes_publication(session_dir: str) -> bool:
    return False


def _write_minutes_extraction_artifact(
    session_dir: str,
    minutes: dict,
    *,
    authority: dict,
    meeting_date: _datetime.date,
) -> tuple[str, str]:
    _document, encoded, digest = _minutes_extraction_document(
        minutes, authority=authority, meeting_date=meeting_date)
    path = os.path.join(session_dir, MINUTES_EXTRACTION_ARTIFACT)

    existing = _read_private_regular(path, limit=_MINUTES_EXTRACTION_MAX_BYTES)
    if existing == encoded:
        return MINUTES_EXTRACTION_ARTIFACT, digest
    _atomic_private_bytes(
        session_dir,
        MINUTES_EXTRACTION_ARTIFACT,
        encoded,
        prefix=f".{MINUTES_EXTRACTION_ARTIFACT}.",
    )
    return MINUTES_EXTRACTION_ARTIFACT, digest


def publish_minutes_computation(
    session_dir: str,
    computation: dict,
    *,
    authority: dict | None = None,
    source_revalidator=None,
    output_dir: str | None = None,
    replace_paths: tuple[str, str] | None = None,
) -> dict:
    """Publish one precomputed result; caller must hold the producer lease.

    `replace_paths` are the (english, bilingual) document paths of a draft
    packet this publication supersedes; when both still exist in the target
    folder they are replaced in place instead of getting a new `-2` name.
    """
    partial = bool(computation.get("partial") or (authority or {}).get("partial"))
    skipped = computation.get("result")
    if skipped is not None:
        if authority is not None:
            retire_minutes_authority(session_dir)
        result = dict(skipped)
        if partial:
            result["partial"] = True
        _write_status(session_dir, result)
        return result

    minutes = computation["minutes"]
    minutes["_review_required"] = (authority or {}).get("review_required", 0)
    english_lines = computation["english_lines"]
    bilingual_lines = computation["bilingual_lines"]
    meeting_date = computation["meeting_date"]
    bilingual_fields_complete = computation["bilingual_fields_complete"]
    self_consistency = computation["self_consistency"]

    # Validate and bound the private semantic record before any DOCX or
    # external-manifest side effect. Publication below recomputes the same
    # canonical bytes after the documents succeed; this early pass makes an
    # invalid/unbounded extraction a fully failed packet, never a DOCX-only
    # partial success.
    if authority is not None:
        _minutes_extraction_document(
            minutes, authority=authority, meeting_date=meeting_date)
        committed = recover_committed_minutes(session_dir, authority)
        if committed is not None:
            return committed

    # 2026-08-06: the .docx lands in THIS MEETING's folder, next to its
    # transcript, summary and open items, unless the caller selected an
    # explicit output directory. The title is known here (the
    # extraction just produced it) and is often the FIRST time it is known, so
    # this is also where a folder created earlier without one gets upgraded.
    title_for_folder = str(minutes.get("meeting_title") or "").strip()
    if output_dir is not None:
        out_dir = os.path.abspath(os.path.expanduser(output_dir))
    else:
        # create=False (2026-08-06 audit, S-1b): the folder is named after the
        # meeting, and the title here is LLM-extracted from the transcript.
        # Creating it while resolving published that name -- a counterparty
        # and a topic -- into the configured folder before anything checked
        # whether meeting content may go there. It is created after the gate.
        existing = meeting_folder.recorded_dir(session_dir)
        out_dir = meeting_folder.resolve(session_dir, title=title_for_folder,
                                         create=False)
        if existing and os.path.isdir(existing):
            # Only rename a folder that is actually on disk. When nothing has
            # been created yet, `resolve` above already named it with the
            # title, so there is nothing to upgrade -- and `retitle` would
            # just log a failed rename of a directory that does not exist.
            meeting_folder.retitle(session_dir, title_for_folder)
            out_dir = meeting_folder.recorded_dir(session_dir) or out_dir
    slug = _slugify(minutes.get("meeting_title", ""), os.path.basename(os.path.normpath(session_dir)))
    date_str = meeting_date.strftime("%Y-%m-%d")
    stem = config.document_stem("minutes", date=date_str, fallback_stem=f"{date_str}-{slug}")
    draft_originals = None
    # S-1b (2026-08-06 audit): the destination is classified and audited
    # BEFORE python-docx creates the file. A refusal means the configured
    # folder is somewhere this meeting's content must not go (a cloud-sync
    # folder, a network share, a place we cannot name), so nothing is written
    # at all -- not even the in-session copy, which has nothing to copy from.
    # The transcript is untouched in the session directory, so the owner fixes
    # the destination and re-runs this job; that is a far better outcome than
    # a .docx of a customer meeting arriving in someone's Dropbox.
    from atomic_publication import PublicationDirectory
    publication = PublicationDirectory(out_dir)
    try:
        if replace_paths is not None:
            targets = tuple(Path(out_dir, os.path.basename(path)) for path in replace_paths)
            originals = (Path(session_dir, "minutes.docx"), Path(session_dir, "minutes-bilingual.docx"))
            for target in targets:
                publication.authorize(session_dir, str(target), "minutes")
            if _unchanged_drafts(targets, originals):
                draft_originals = originals
                docx_path, bilingual_docx_path = map(str, targets)
        if draft_originals is None:
            docx_path = config.unique_path(out_dir, stem, "docx")
            chosen_stem = os.path.splitext(os.path.basename(docx_path))[0]
            bilingual_docx_path = config.unique_path(out_dir, f"{chosen_stem}-Bilingual", "docx")
            publication.authorize(session_dir, docx_path, "minutes")
            publication.authorize(session_dir, bilingual_docx_path, "minutes")
    except export_policy.ExportRefused as refusal:
        decision = refusal.decision
        detail = decision.warning if decision else str(refusal)
        print(f"[minutes] REFUSED minutes packet in {out_dir!r}: {detail}",
              flush=True)
        result = {"status": "refused", "reason": "export_refused",
                  "detail": detail,
                  "destination_class": (decision.destination.destination_class
                                        if decision else None),
                  "docx_path": None}
        if authority is not None:
            retire_minutes_authority(session_dir)
        _write_status(session_dir, result)
        # Written to minutes.json first, so the reason survives, and THEN
        # re-raised. `post_job_runner.run_minutes` only raises when the status
        # is "complete", so returning here reported the post-job as complete
        # for a meeting that produced no document -- the frontend would show
        # minutes done with no artifact. notes and open-items both surface
        # their refusal; this makes minutes the third, not the odd one out.
        raise
    # Only NOW is the directory created. Making it before the gate left an
    # empty Malbit folder sitting in whatever cloud-synced place was
    # configured, for an export we then refused -- no meeting content in it,
    # but still a folder we had just decided we should not be writing into.
    _write_minutes_packet(
        minutes, english_lines, bilingual_lines, docx_path,
        bilingual_docx_path, meeting_date, publication=publication,
        draft_originals=draft_originals)
    # S-1: the ~/Documents copy carries no session id in its name, so purge
    # can only find it through this manifest. The in-session copy below is
    # already covered by the session-directory walk.
    if not external_artifacts.record(session_dir, docx_path, "minutes"):
        raise MinutesRetryable("minutes external manifest could not commit")
    if not external_artifacts.record(session_dir, bilingual_docx_path, "minutes"):
        raise MinutesRetryable("minutes bilingual manifest could not commit")

    _copy_atomic(docx_path, os.path.join(session_dir, "minutes.docx"))
    _copy_atomic(bilingual_docx_path,
                 os.path.join(session_dir, "minutes-bilingual.docx"))

    result = {
        "canonical_docx_sha256": hashlib.sha256(Path(session_dir, "minutes.docx").read_bytes()).hexdigest(),
        "canonical_bilingual_docx_sha256": hashlib.sha256(Path(session_dir, "minutes-bilingual.docx").read_bytes()).hexdigest(),
        "status": "complete",
        "docx_path": docx_path,
        "bilingual_docx_path": bilingual_docx_path,
        "generated_at": _datetime.datetime.now(_datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": MINUTES_MODEL,
        "document_langs": ["en", "en+ko"],
        "line_count": len(english_lines),
        "review_required": minutes["_review_required"],
        "untranslated_turns": minutes.get("_untranslated_turns", 0),
        "topic_count": len(minutes.get("topics") or []),
        "bilingual_fields_complete": bilingual_fields_complete,
        "points_dropped_uncited": minutes.get("points_dropped_uncited", 0),
        "points_dropped_unpaired": minutes.get("points_dropped_unpaired", 0),
        "self_consistency": self_consistency,
    }
    if partial:
        result["partial"] = True
    if authority is not None:
        if source_revalidator is not None:
            source_revalidator()
        _document, _encoded, expected_digest = _minutes_extraction_document(
            minutes, authority=authority, meeting_date=meeting_date)
        _write_publication_intent(session_dir, authority, expected_digest)
        artifact_name, artifact_digest = (
            _write_minutes_extraction_artifact(
                session_dir, minutes, authority=authority,
                meeting_date=meeting_date,
            )
        )
        result["extraction_artifact"] = artifact_name
        result["extraction_artifact_sha256"] = artifact_digest
    try:
        _write_status(session_dir, result)
        if authority is not None:
            try:
                verify_minutes_publication(session_dir, expected_status=result)
            except (OSError, RuntimeError, ValueError) as exc:
                raise MinutesRetryable("minutes publication readback failed") from exc
        if source_revalidator is not None:
            source_revalidator()
        if authority is not None:
            _unlink_minutes_member(session_dir, MINUTES_EXTRACTION_INTENT)
            _fsync_directory(session_dir)
    except BaseException:
        # A status publication failure means this invocation did not complete.
        # Fail closed by removing its private trusted extraction rather than
        # leaving a record consumers could mistake for a committed producer.
        if authority is not None:
            try:
                os.unlink(os.path.join(session_dir, MINUTES_EXTRACTION_ARTIFACT))
            except FileNotFoundError:
                pass
            status = _read_minutes_status(session_dir)
            if isinstance(status, dict) and (
                status.get("extraction_artifact_sha256")
                == result.get("extraction_artifact_sha256")
            ):
                _unlink_minutes_member(session_dir, "minutes.json")
            _unlink_minutes_member(session_dir, MINUTES_EXTRACTION_INTENT)
            _fsync_directory(session_dir)
        raise
    return result


def generate_minutes(session_dir: str, *, client=None) -> dict:
    """Compatibility orchestrator for direct/manual generation.

    The scheduled isolated runner uses the same compute/publish functions but
    supplies an admitted immutable snapshot and a publication lease around
    the latter.  Direct callers retain the historical one-call API.
    """
    if client is None:
        # Production/manual callers must enter through the lifecycle-aware
        # runner so a tombstoned/purged session can never be recreated.
        from pathlib import Path
        import post_job_runner

        post_job_runner.run_minutes(Path(session_dir))
        status = _read_minutes_status(session_dir)
        if status is None:
            raise RuntimeError("minutes admitted runner produced no status")
        return status
    if os.environ.get("MALBIT_EVAL_MOCK") != "1":
        raise RuntimeError(
            "direct minutes clients are test-only; use the admitted runner")
    transcript_path = summarize.preferred_transcript_path(session_dir)
    with open(transcript_path, encoding="utf-8") as source:
        transcript_text = source.read()
    try:
        with open(
            os.path.join(session_dir, "utterances.jsonl"), encoding="utf-8"
        ) as source:
            utterances_text = source.read()
    except OSError:
        utterances_text = ""
    computation = compute_minutes_snapshot(
        transcript_text,
        utterances_text=utterances_text,
        meeting_date=_meeting_date(session_dir),
        client=client,
    )
    return publish_minutes_computation(session_dir, computation)


def _write_status(session_dir: str, result: dict) -> None:
    _atomic_private_bytes(
        session_dir,
        "minutes.json",
        json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8"),
        prefix=".minutes-status.",
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: minutes.py <session_dir>")
    # CLI always routes through the admitted runner; never permit an ambient
    # environment mock flag to turn a production path back into direct writes.
    import post_job_runner

    exit_code = post_job_runner.main(
        ["post_job_runner.py", "minutes", os.path.abspath(sys.argv[1])])
    if exit_code:
        raise SystemExit(exit_code)
    status = _read_minutes_status(sys.argv[1])
    if status is None:
        raise SystemExit("minutes runner produced no status")
    print(json.dumps(status, ensure_ascii=False, indent=2))
