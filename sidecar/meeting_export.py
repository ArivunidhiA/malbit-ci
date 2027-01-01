"""Project a sealed meeting's readable artifacts into its own folder.

The transcript and the summary are the two things a user most obviously owns
after a meeting, and until 2026-08-06 neither ever left
`~/Library/Application Support/Malbit/sessions/<uuid>/` — a directory macOS
hides by default, under a name that is a UUID. The minutes `.docx` was
exported; the record it was drawn FROM was not.

This module writes both into the meeting's folder (see `meeting_folder.py`),
as Markdown rather than the raw internal formats:

  * `Transcript.md` — the committed lines, with speaker and time, both
    languages preserved. Derived from `transcript.txt`, which stays the
    authoritative record; this is a projection, never a replacement.
  * `Summary.md` — the generated summary, if one exists.

Both are idempotent and safe to re-run: a re-projection after a correction
overwrites its own output and nothing else. Neither ever writes INTO the
session directory (the audio/transcript-separation rule), and both record
their absolute path in the session's external-artifact manifest so a purge
removes them.

Failure is never fatal. A meeting whose summary cannot be projected still
has its transcript, its minutes and its audio; raising here would turn a
cosmetic export problem into a failed seal.

Bilingual summary projection runs on the post-job worker. Reuse verified
verbatim rolling captions. Other bullets still need local translation and
may vary across re-projections. Transcript export never calls a translator.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import time

import config
import doc_language
import export_policy
import external_artifacts
import session_lifecycle
import meeting_folder

TRANSCRIPT_NAME = "Transcript.md"
SUMMARY_NAME = "Summary.md"


def enabled() -> bool:
    """The documents artifact choice controls the whole projection.

    Defaults ON, unlike the LLM-backed post-jobs: this writes no new content
    and calls no model — it copies what the meeting already produced into a
    place its owner can find. Withholding that by default would be choosing
    for the user that they should not have their own transcript.
    """
    import config

    return config.artifact_enabled("documents")


def _write(path: str, text: str, session_dir: str, kind: str) -> str | None:
    """Authorize, then atomically write, then record. Returns the path, or None.

    2026-08-06 audit (S-1b): the authorization comes FIRST and the write does
    not happen without it. This module projects the transcript itself -- the
    most sensitive artifact any of the End-of-Meeting writers produce -- and
    until now it wrote it into whatever `~/Documents/Malbit` resolved to
    without ever asking whether that folder leaves the Mac.
    """
    from atomic_publication import PublicationDirectory
    path = os.path.abspath(path)
    directory = PublicationDirectory(os.path.dirname(path))
    payload = text.encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    try:
        claims = external_artifacts.read_entries_strict(session_dir)
        stem, ext = os.path.splitext(path)
        numbered = re.compile(re.escape(stem) + r" \(Malbit [0-9]+\)" + re.escape(ext))
        # Keep refreshing the same copy even after the owner moves a conflicting file.
        previous = None
        for entry in reversed(claims):
            candidate = entry["path"]
            if entry["kind"] != kind or (candidate != path and not numbered.fullmatch(candidate)):
                continue
            directory.authorize(session_dir, candidate, kind)
            if external_artifacts.verify_owned_path(candidate, entry.get("ownership")):
                previous = entry["ownership"]
                path = candidate
                if previous["sha256"] == digest:
                    return path
                break
        if previous is None:
            taken = {entry["path"] for entry in claims}
            for number in range(1, external_artifacts.MANIFEST_MAX_ENTRIES + 1):
                candidate = path if number == 1 else f"{stem} (Malbit {number}){ext}"
                if candidate not in taken and not os.path.lexists(candidate):
                    path = candidate
                    break
            else:
                return None
            directory.authorize(session_dir, path, kind)
    except external_artifacts.ManifestIncompleteError as exc:
        raise session_lifecycle.SessionWorkBusy("projection receipt unavailable") from exc
    except export_policy.ExportRefused as refusal:
        decision = refusal.decision
        print(f"[meeting-export] REFUSED {kind} -> {path!r}: "
              f"{decision.warning if decision else refusal}", flush=True)
        return None
    except (export_policy.AuditRejected, export_policy.AuditTampered,
            OSError, ValueError, TypeError) as exc:
        # An export we cannot AUDIT is one we do not perform. Contained here
        # rather than allowed to escape, because this module's contract is
        # that a projection failure never fails the seal.
        print(f"[meeting-export] could not authorize {kind} -> {path!r}: "
              f"{exc}", flush=True)
        return None
    try:
        # Only now is the folder created. `meeting_folder.resolve()` used to
        # create it on the way IN, which meant a refused export still left a
        # directory named `<date> <meeting title>` behind -- and the title is
        # LLM-extracted from the transcript, so on an iCloud-synced Documents
        # folder the counterparty name and the topic were uploaded to Apple
        # after the gate had said no. An empty folder is not "no content".
        name = os.path.basename(path)
        temporary = ".malbit-" + secrets.token_hex(16) + ".tmp"
        ownership = {}

        def render(output):
            output.write(payload)
            info = os.fstat(output.fileno())
            ownership.update(sha256=digest, size=len(payload), device=info.st_dev,
                             inode=info.st_ino, uid=info.st_uid, token=secrets.token_hex(32))

        with directory:
            try:
                directory.write_reserved(temporary, render)
                if previous is None:
                    external_artifacts.record_owned(session_dir, path, kind, **ownership)
                    directory.promote(temporary, name, exclusive=True)
                else:
                    external_artifacts.refresh_projection(
                        session_dir, path, kind, previous,
                        dict(ownership, schema=external_artifacts.OWNERSHIP_SCHEMA),
                        lambda: directory.promote(temporary, name))
            finally:
                directory.remove(temporary)
    except (OSError, external_artifacts.ManifestIncompleteError) as exc:
        raise session_lifecycle.SessionWorkBusy("projection publication incomplete") from exc
    return path


def _read(session_dir: str, name: str) -> str | None:
    try:
        with open(os.path.join(session_dir, name), encoding="utf-8") as handle:
            return handle.read()
    except OSError:
        return None


def _header(title: str, subtitle: str) -> str:
    return f"# {title}\n\n_{subtitle}_\n\n"


def _export_state(session_dir: str) -> dict:
    try:
        with open(os.path.join(session_dir, "session.json"), encoding="utf-8") as source:
            state = json.load(source)
    except FileNotFoundError:
        return {}  # Legacy meeting without lifecycle metadata.
    if not isinstance(state, dict) or not isinstance(state.get("record_incomplete_counts") or {}, dict):
        raise ValueError("invalid meeting state")
    return state


def recovery_notice_text(state: dict, langs: str) -> str:
    counts = state.get("record_incomplete_counts") or {}
    review = counts.get("review_required", 0)
    if any(counts.get(k) for k in ("pending_final_jobs", "open_capture_intervals", "admitted_mt_jobs")):
        en = "Transcript processing is incomplete. Check the final record before sharing."
        ko = "녹취록 처리가 완료되지 않았습니다. 공유하기 전에 최종 기록을 확인하세요."
    elif type(review) is int and review > 0:
        en = (f"Transcript incomplete. {review} audio range{'s' if review != 1 else ''} "
              f"{'lacks' if review == 1 else 'lack'} verified automatic text. Saved human reviews are separate.")
        ko = (f"녹취록이 불완전합니다. 녹음 구간 {review}개는 자동 녹취로 확인되지 않았습니다. "
              "저장된 사용자 검토는 별도입니다.")
    elif state.get("record_complete") is False or state.get("lifecycle_state") == "complete_degraded":
        en = "Transcript incomplete. Review before sharing."
        ko = "녹취록이 불완전합니다. 공유하기 전에 확인하세요."
    else:
        return ""
    return doc_language.label(en, ko, langs)


def _recovery_notice(state: dict, langs: str) -> str:
    notice = recovery_notice_text(state, langs)
    return f"> **{notice}**\n\n" if notice else ""


def project_transcript(session_dir: str, *, folder: str,
                       meeting_label: str) -> str | None:
    """The transcript, in whatever languages were actually spoken.

    Deliberately NOT subject to `config.document_langs()`, and the Settings
    help text says so in the same breath as the promise: "The transcript
    always keeps what was actually said." It is a record of speech, not an
    authored document -- translating it would replace evidence with a
    rendering of evidence, and the owner's stated fallback for a bad
    transcript is re-listening to the clip against it.
    """
    import summarize

    transcript_path = summarize.preferred_transcript_path(session_dir)
    try:
        state = _export_state(session_dir)
        with open(transcript_path, encoding="utf-8") as handle:
            body = handle.read()
    except (OSError, ValueError):
        body = None
    if body is None or not body.strip():
        return None
    source_note = (" · post-meeting repaired archive"
                   if os.path.basename(transcript_path) == "transcript_archive.txt" else "")
    text = _header(f"Transcript — {meeting_label}",
                   "Malbit · translated on-device, nothing left this device" + source_note)
    text += _recovery_notice(state, "en+ko")
    if " Room (" in body:
        text += ("_Speaker note: Room identifies the laptop microphone channel; "
                 "it is not person-level diarization and may include multiple people._\n\n")
    text += "```\n" + body.rstrip("\n") + "\n```\n"
    return _write(os.path.join(folder, TRANSCRIPT_NAME), text, session_dir,
                  "transcript_export")


# --------------------------------------------------------------------------
# Summary.md in the configured document language (2026-08-07).
#
# `summarize.py` writes summary.txt in a fixed shape (§5.6): an ALL-CAPS
# section label per block, then `- <fact>  [L3, L7]` bullets under it. That
# shape is what makes a language pass possible without a second model call
# over the whole document: the SECTION LABELS are chrome and get fixed
# translations, the CITATIONS are line ids and must survive byte-identical,
# and only the fact itself is content that needs translating.
#
# Anything the shape does not recognise -- the v1 fallback summary, which is
# free prose with its own headings, or a future section -- is treated as
# content and offered to the same en->ko pass, so an unusual summary still
# renders in the chosen language instead of silently staying English.
#
# "Unrecognised means English" would be wrong, though, and wrong for the very
# shape that clause names (2026-08-07, from review): the v1 prompt
# (`summarize._SUMMARY_PROMPT`) REQUIRES a `주요 내용 (한국어)` section whose
# bullets are Korean, and v1 is the live fallback for any v2 failure. The
# source-language check lives in `doc_language.render_korean`, which returns
# "" for text that is already Korean -- so those lines pass through untouched
# instead of being asked to translate Korean into Korean and printed beneath
# themselves.
# --------------------------------------------------------------------------

_SECTION_KO = {
    "(This summary does not cover the full transcript.)": "(이 요약은 전체 대화록을 포함하지 않습니다.)",
    "DECISIONS": "결정 사항",
    "ACTION ITEMS": "조치 사항",
    "OPEN QUESTIONS": "미결 질문",
    "KEY POINTS": "주요 내용",
    "QUALITY DECISIONS": "품질 관련 결정 사항",
    "CORRECTIVE ACTIONS": "시정 조치",
    "OPEN QUALITY QUESTIONS": "품질 관련 미결 질문",
    "QUALITY FINDINGS": "품질 점검 결과",
    "CHANGE DECISIONS": "변경 관련 결정 사항",
    "CHANGE ACTIONS": "변경 관련 조치 사항",
    "OPEN CHANGE QUESTIONS": "변경 관련 미결 질문",
    "CHANGE SCOPE AND IMPACT": "변경 범위 및 영향",
    "PRODUCTION DECISIONS": "생산 관련 결정 사항",
    "PRODUCTION ACTIONS": "생산 관련 조치 사항",
    "OPEN PRODUCTION QUESTIONS": "생산 관련 미결 질문",
    "PRODUCTION STATUS": "생산 현황",
    "SUPPLIER DECISIONS": "협력사 관련 결정 사항",
    "SUPPLIER ACTIONS": "협력사 관련 조치 사항",
    "OPEN SUPPLIER QUESTIONS": "협력사 관련 미결 질문",
    "SUPPLIER UPDATES": "협력사 관련 진행 상황",
    "MAINTENANCE DECISIONS": "유지보수 관련 결정 사항",
    "MAINTENANCE ACTIONS": "유지보수 관련 조치 사항",
    "OPEN MAINTENANCE QUESTIONS": "유지보수 관련 미결 질문",
    "EQUIPMENT STATUS": "설비 현황",
    # v1's English heading. Its Korean sibling (`주요 내용 (한국어)`) is
    # deliberately absent: it falls through to the content branch, where
    # `render_korean` returns "" for text that is already Korean and the line
    # is emitted unchanged -- which is the correct rendering of a Korean
    # heading in a Korean document.
    "SUMMARY (English)": "요약",
}
# Empty section labels describe coverage and must survive model failure.
_EMPTY_SECTION_KO = {
    "(none stated)": "(없음)", "(summary incomplete)": "(요약 미완료)",
    "(review transcript excerpts)": "(대화록 발췌 검토 필요)",
}
_EXCERPT = "Transcript excerpt (needs review) — "
_EXCERPT_KO = "대화록 발췌 (검토 필요) — "

_BULLET = re.compile(r"^(\s*[-•*]\s+)(.*)$")
# The `  [L3, L7]` citation suffix render_summary_v2 appends. Held out of the
# translation and re-appended verbatim: a citation is the reader's way back to
# the transcript line, and a model that "helpfully" renumbered one would break
# the only check a Korean reader has on a Korean sentence.
#
# Anchored to the END of the line, which is where `_cite_suffix` puts it. A
# `[L2]` in the middle of a sentence is left in the text and goes to the model
# with it: that is narrower than "citations survive byte-identical", but the
# alternative -- pulling tokens out of the middle of a sentence and hoping to
# put them back in the right place in a language with different word order --
# is worse than the problem.
_CITE = re.compile(r"\s*\[L\d+(?:,\s*L\d+)*\]\s*$")


def _summary_parts(body: str) -> list[tuple[str, str, str, str]]:
    """summary.txt split into (kind, prefix, text, suffix) per line.

    kind is "blank", "section" (chrome with a known translation), or "content"
    (a fact that needs the en->ko pass).
    """
    parts: list[tuple[str, str, str, str]] = []
    for raw in body.rstrip("\n").split("\n"):
        if not raw.strip():
            parts.append(("blank", "", raw, ""))
            continue
        if raw.strip() in _SECTION_KO:
            parts.append(("section", "", raw.strip(), ""))
            continue
        pending = re.fullmatch(r"\(([1-9][0-9]*) later lines not yet summarised\)", raw)
        if pending:
            parts.append(("pending", pending[1], raw, ""))
            continue
        match = _BULLET.match(raw)
        prefix, rest = (match.group(1), match.group(2)) if match else ("", raw)
        cite_match = _CITE.search(rest)
        suffix = cite_match.group(0) if cite_match else ""
        if suffix:
            rest = rest[: -len(suffix)]
        parts.append(("content", prefix, rest, suffix))
    return parts


def _stacked(prefix: str, en: str, ko: str, suffix: str, langs: str) -> str:
    """One BODY line: English, Korean, or English with Korean under it.

    Two trailing spaces are Markdown's hard break, which is what makes "under"
    true in a rendered document and not only in the raw file; the Korean is
    indented to the English text column so a bullet's translation still reads
    as part of that bullet in plain text.

    `suffix` (the `[L3, L7]` citation) rides with whichever line is the
    document's primary one -- the Korean line in ko, the English line in en+ko
    -- because printing the same citation twice under one fact makes the
    reader check whether they are two different citations.
    """
    # A translation that came back with a newline in it would end the bullet's
    # continuation and turn its own remainder into a top-level paragraph. One
    # fact is one line here, in both languages.
    ko = " ".join(ko.split()) if ko else ko
    if langs == "ko":
        return prefix + (ko or en) + suffix
    if langs == "en" or not ko:
        return prefix + en + suffix
    return f"{prefix}{en}{suffix}  \n{' ' * len(prefix)}{ko}"


def _summary_source_twins(session_dir: str, body: str) -> dict:
    """Reuse only a uniquely cited, unchanged caption pair in this summary."""
    try:
        import summarize
        from minutes import korean_mismatch
        from terminology import TerminologyEngine
        from translate_validators import is_untranslated_final, production_blocking_failures
        summary = json.loads(_read(session_dir, "summary.json") or "null")
        # Rolling citations start at one. Batch summaries use a different numbering scheme.
        if (not isinstance(summary, dict) or not isinstance(summary.get("rolling"), dict)
                or not isinstance(summary.get("source_lines"), list)
                or summarize.render_summary_v2(summary).strip() != body.strip()):
            return {}
        with open(summarize.preferred_transcript_path(session_dir), encoding="utf-8") as source:
            entries = summarize.parse_transcript_text(source.read(), citation_markers=True)
        rows = dict(enumerate(entries, 1))
        cited = {}
        for row in summary["source_lines"]:
            if not isinstance(row, dict):
                return {}
            cited.setdefault(row.get("line_id"), []).append(row)
        terms = TerminologyEngine()
        paired = {}
        for source_id, matches in cited.items():
            entry = rows.get(source_id)
            if type(source_id) is not int or len(matches) != 1 or entry is None or entry["lang"] not in {"en", "ko"}:
                continue
            row = matches[0]
            if (row.get("original"), row.get("translation")) != (entry["original"], entry["translation"]):
                continue
            en, ko = ((entry["original"], entry["translation"]) if entry["lang"] == "en"
                      else (entry["translation"], entry["original"]))
            if (not en or doc_language.is_korean(en) or not doc_language.is_korean(ko)
                    or korean_mismatch(ko, en) or production_blocking_failures(en, ko, "en-ko")):
                continue
            # A stored caption may predate the current protected terms or glossary.
            ko = config.scrub_counterparty_name(ko)
            request = terms.protect_request(en)
            if (any(term not in ko for term in request.protected_map.values())
                    or any(target not in ko for _, target in request.glossary_map.values())):
                continue
            citation = f"[L{source_id}]"
            paired[(citation, en, "en-ko")] = ko
            if entry["lang"] == "ko" and ko == entry["original"]:
                # An English caption was not necessarily present when the
                # excerpt was first saved. Recheck it in its own direction.
                request = terms.protect_request(ko)
                if (config.scrub_counterparty_name(en) == en
                        and not is_untranslated_final(ko, en, "ko-en")
                        and not production_blocking_failures(ko, en, "ko-en")
                        and all(term in en for term in request.protected_map.values())
                        and all(target.casefold() in en.casefold()
                                for target, _ in request.glossary_map.values())):
                    paired[(citation, ko, "ko-en")] = en
        return paired
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {}


def _render_summary_body(body: str, langs: str, translator=None, *, source_twins=None) -> str:
    """The summary's BODY in the chosen language.

    Everything in the body STACKS (Korean under English), which is the
    convention the Settings help text states and the open-items tracker
    already ships. Only the file's own header joins inline, and says why where
    it is written.
    """
    if langs == "en":
        return body
    parts = _summary_parts(body)
    sources = [text.removeprefix(_EXCERPT) if kind == "content" and text.strip() not in _EMPTY_SECTION_KO
               else "" for kind, _p, text, _s in parts]
    # A multiple citation cannot match the single-line key.
    twins = source_twins or {}
    paired = [twins.get((suffix.strip(), source, "en-ko"), "")
              for source, (_, _, _, suffix) in zip(sources, parts)]
    # Reserve five seconds of the 20 s export target for file publication.
    translated = doc_language.render_korean(
        ["" if ko else source for source, ko in zip(sources, paired)], translator,
        budget_seconds=15.0 if translator is None else None)
    korean = [ko or fallback for ko, fallback in zip(paired, translated)]

    out: list[str] = []
    for (kind, prefix, text, suffix), ko in zip(parts, korean):
        if kind == "blank":
            out.append(text)
        elif kind == "pending":
            out.append(_stacked("", text, f"(후속 발언 {prefix}개는 아직 요약되지 않았습니다.)", "", langs))
        elif kind == "section":
            out.append(_stacked("", text, _SECTION_KO.get(text, ""), "", langs))
        elif text.strip() in _EMPTY_SECTION_KO:
            out.append(_stacked(prefix, text, _EMPTY_SECTION_KO[text.strip()], suffix, langs))
        elif text.startswith(_EXCERPT):
            original = text.removeprefix(_EXCERPT)
            if langs == "en+ko" and (english := twins.get((suffix.strip(), original, "ko-en"))):
                text, ko = _EXCERPT + english, original
            localized = _EXCERPT_KO + (ko or original)
            if langs == "en+ko" and not ko:
                out.append(prefix + _EXCERPT.rstrip(" —") + " / " + localized + suffix)
            else:
                out.append(_stacked(prefix, text, localized, suffix, langs))
        else:
            out.append(_stacked(prefix, text, ko, suffix, langs))
    return "\n".join(out) + "\n"


def _summary_inputs(session_dir: str, langs: str):
    """Read the effective projection inputs, including the selected caption pairs."""
    directory = os.stat(session_dir)
    state = _export_state(session_dir)
    if state.get("summary_recovery") is not None:
        if (state.get("post_jobs") or {}).get("summary") != "complete":
            return None
        from summary_recovery import read_pair
        body, _ = read_pair(session_dir, state)
    else:
        body = _read(session_dir, "summary.txt")
    if not body or not body.strip():
        return None
    identity = (directory.st_dev, directory.st_ino, state.get("session_id"),
                state.get("recorder_incarnation"), state.get("summary_recovery"))
    twins = _summary_source_twins(session_dir, body) if langs != "en" else {}
    return identity, body, _recovery_notice(state, langs), _recovery_notice(state, "en"), twins


def project_summary(session_dir: str, *, folder: str, meeting_label: str,
                    langs: str | None = None, translator=None) -> str | None:
    follows_settings = not langs
    langs = langs or config.document_langs()
    try:
        snapshot = _summary_inputs(session_dir, langs)
    except (OSError, ValueError):
        return None
    if snapshot is None:
        return None
    _, body, notice, english_notice, twins = snapshot

    def publish(text):
        # Serialize exporters only during revalidation and publication. The
        # outer producer lease still fences purge throughout the projection.
        session_id = os.path.basename(os.path.normpath(session_dir))
        with session_lifecycle.exclusive_operation(session_id, "summary-export-publication"):
            try:
                current = _summary_inputs(session_dir, langs)
            except (OSError, ValueError):
                current = None
            if current != snapshot or (follows_settings and config.document_langs() != langs):
                raise session_lifecycle.SessionWorkBusy("summary source changed during projection")
            return _write(os.path.join(folder, SUMMARY_NAME), text, session_dir, "summary_export")

    if langs != "en" and translator is None:
        # Korean costs one local model call per bullet, which can take minutes
        # while the model is busy with captions. The English summary is owed
        # now: it is written first and replaced when the Korean is ready.
        english = _summary_text(body, "en", meeting_label, english_notice)
        publish(english)
    text = _summary_text(body, langs, meeting_label, notice, translator, source_twins=twins)
    return publish(text)


def _summary_text(body: str, langs: str, meeting_label: str, notice: str, translator=None, *, source_twins=None) -> str:
    # The "Malbit ·" provenance stamp sits OUTSIDE the label so en+ko does not
    # print the product's own name twice in one subtitle.
    text = _header(
        doc_language.label("Summary", "요약", langs) + f" — {meeting_label}",
        "Malbit · " + doc_language.label(
            "generated on-device from this meeting's transcript",
            "이 회의의 전사본에서 기기 내에서 생성됨", langs))
    text += notice
    text += _render_summary_body(body, langs, translator, source_twins=source_twins).rstrip("\n") + "\n"
    return text


_BUSY_TRIES = 5  # with the pauses below: about 8 s before giving up
_BUSY_PAUSE_SEC = 0.5


def _owed_dir() -> str:
    """One small file per meeting whose copy is still owed (outside every session folder)."""
    from platform_paths import application_data_root

    return os.path.join(str(application_data_root()), "export-owed")


def _project_with_retry(session_dir: str, title: str = "") -> tuple[list[str], bool]:
    """(paths written, True when the lifecycle lock stayed busy so the copy is still owed)."""
    session_id = os.path.basename(os.path.normpath(session_dir))
    pause = _BUSY_PAUSE_SEC
    for attempt in range(1, _BUSY_TRIES + 1):
        try:
            with session_lifecycle.artifact_producer(session_id):
                return _project_session_admitted(session_dir, title=title), False
        except session_lifecycle.SessionPurged:
            return [], False
        except session_lifecycle.SessionWorkBusy as exc:
            print(f"[meeting-export] busy [{session_id}] try {attempt}/{_BUSY_TRIES}: "
                  f"{session_lifecycle.failure_reason(exc)}", flush=True)
            if attempt == _BUSY_TRIES or not session_lifecycle.lease_retryable(exc):
                break
            time.sleep(pause)
            pause *= 2
    return [], True


def project_session(session_dir: str, *, title: str = "") -> list[str]:
    """Copy this meeting's documents into its folder. The copy is what the user
    opens, so a lifecycle lock that stays busy is logged and kept as owed work:
    the next start, and the next meeting's save, try again (``retry_owed``)."""
    session_id = os.path.basename(os.path.normpath(session_dir))
    written, owed = _project_with_retry(session_dir, title)
    marker = os.path.join(_owed_dir(), session_id)
    if owed:
        print(f"[meeting-export] NOT written [{session_id}]: the copy in the meeting folder "
              f"is owed; it is tried again at the next start or the next meeting's save", flush=True)
        try:
            os.makedirs(os.path.dirname(marker), exist_ok=True)
            with open(marker, "w", encoding="utf-8") as handle:
                handle.write(os.path.abspath(session_dir))
        except OSError as exc:
            print(f"[meeting-export] could not keep [{session_id}] as owed: "
                  f"{session_lifecycle.failure_reason(exc)}", flush=True)
    else:
        with contextlib.suppress(OSError):
            os.unlink(marker)
        retry_owed(skip=session_id)
    return written


def retry_owed(*, skip: str = "") -> int:
    """Try again every meeting whose copy is owed; returns how many were written."""
    try:
        names = os.listdir(_owed_dir())
    except OSError:
        return 0
    done = 0
    for name in names:
        if name == skip:
            continue
        marker = os.path.join(_owed_dir(), name)
        try:
            with open(marker, encoding="utf-8") as handle:
                session_dir = handle.read().strip()
        except OSError:
            continue
        if os.path.basename(os.path.normpath(session_dir)) != name or not os.path.isdir(session_dir):
            with contextlib.suppress(OSError):
                os.unlink(marker)  # the meeting is gone
            continue
        written, owed = _project_with_retry(session_dir)
        if not owed:
            with contextlib.suppress(OSError):
                os.unlink(marker)
            done += bool(written)
    return done


def _project_session_admitted(session_dir: str, *, title: str = "") -> list[str]:
    """Project every readable artifact this session has. Never raises.

    Returns the paths written (possibly empty). Called at seal and again
    after the summary post-job completes, so the summary appears as soon as
    it exists rather than only on the next launch.
    """
    if not enabled():
        return []
    try:
        # create=False: resolving must not be what publishes the meeting's
        # title into a synced folder. `_write` creates it after the gate.
        folder = meeting_folder.resolve(session_dir, title=title, create=False)
        label = os.path.basename(os.path.normpath(folder))
        written = [
            project_transcript(session_dir, folder=folder, meeting_label=label),
            project_summary(session_dir, folder=folder, meeting_label=label),
        ]
        return [path for path in written if path]
    except (session_lifecycle.SessionWorkBusy, session_lifecycle.SessionPurged):
        raise  # Preserve the outer retry and purge barriers.
    except Exception as exc:                     # pragma: no cover - defensive
        print(f"[meeting-export] skipped for {session_dir}: {exc}", flush=True)
        return []
