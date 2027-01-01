"""Safe, local learning from an explicit transcript correction.

This module deliberately learns less than it could.  A correction is strong
human evidence for the exact line the person edited, but it is not permission
to invent a global semantic rule.  Consequently:

* a narrow, single-span Latin proper-name spelling may become an ASR rewrite;
* every other inferred term mapping is retained as a disabled candidate;
* an MT correction becomes exact-sentence translation memory only.  It never
  becomes a global glossary entry and fuzzy retrieval remains separately off.

All records retain the session/utterance/original-text provenance needed to
audit or reverse the result.  No model-generated row enters the human tier.
"""
from __future__ import annotations

from difflib import SequenceMatcher
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import threading
import unicodedata
from typing import Any

from config import has_configured_counterparty_particle
from layer_a import preserves_name_facts
from platform_paths import refuse_isolated_owner_glossary
from translation_memory import manual_correction_order


_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*|[가-힣]+|[^\w\s]", re.UNICODE)
_LATIN_ENTITY = re.compile(r"^[A-Za-z][A-Za-z0-9-]*(?:\s+[A-Za-z][A-Za-z0-9-]*){0,2}$")
_TM_WRITE_LOCK = threading.RLock()
_COMPANY_CONTEXT_CUES = (
    "회사", "업체", "담당", "고객", "공급", "협력사", "법인", "본사",
)


def _normalise(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFC", str(value or "")).split())


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _read_jsonl(path: Path, *, strict: bool = False) -> list[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as source:
            try:
                refuse_isolated_owner_glossary(source)
            except (OSError, ValueError):
                if strict:
                    raise
                return []
            lines = source.read().splitlines()
    except FileNotFoundError:
        return []
    except OSError:
        if strict:
            raise
        return []
    rows: list[dict[str, Any]] = []
    for line in lines:
        try:
            row = json.loads(line)
        except (ValueError, TypeError):
            if strict:
                raise
            continue
        if isinstance(row, dict):
            rows.append(row)
        elif strict:
            raise ValueError("personal translation memory contains a non-object row")
    return rows


def _sync_parent(path: Path) -> None:
    if os.name != "nt":
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        _sync_parent(path)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _utterance(session_dir: str, utt_id: str) -> dict[str, Any] | None:
    """Return the last durable version of an utterance (recovery may append)."""
    match = None
    for row in _read_jsonl(Path(session_dir) / "utterances.jsonl"):
        if str(row.get("id") or row.get("utt_id") or "") == utt_id:
            match = row
    return match


def infer_single_replacement(before: str, after: str) -> tuple[str, str] | None:
    """Extract one bounded replacement; refuse deletions, additions and edits
    spread across a sentence.  This prevents a line rewrite from accidentally
    becoming a global dictionary rule.
    """
    left, right = _TOKEN.findall(_normalise(before)), _TOKEN.findall(_normalise(after))
    changes = [op for op in SequenceMatcher(a=left, b=right, autojunk=False).get_opcodes()
               if op[0] != "equal"]
    if len(changes) != 1 or changes[0][0] != "replace":
        return None
    _, a0, a1, b0, b1 = changes[0]
    if not (1 <= a1 - a0 <= 3 and 1 <= b1 - b0 <= 3):
        return None
    heard, correct = " ".join(left[a0:a1]), " ".join(right[b0:b1])
    if not (2 <= len(heard) <= 48 and 2 <= len(correct) <= 48):
        return None
    return heard, correct


def _safe_entity_rewrite(heard: str, correct: str) -> bool:
    """One edit may auto-activate only an unmistakable Latin name spelling.

    uppercase acronyms and clearly capitalized names qualify. Common
    lower-case words and semantic Korean rewrites stay candidates.  A modest
    spelling-similarity floor rejects unrelated substitutions.
    """
    if not (_LATIN_ENTITY.fullmatch(heard) and _LATIN_ENTITY.fullmatch(correct)):
        return False
    if not preserves_name_facts(heard, correct):
        return False
    tokens = correct.split()
    entity_shape = all(token.isupper() or token[:1].isupper() for token in tokens)
    if not entity_shape:
        return False
    # Unknown all-caps identifiers are high-signal. Title-cased words are not:
    # sentence-initial capitalization could turn a mundane spelling edit into
    # a global name rule. Permit title case only when the signed/local glossary
    # already establishes the canonical surface as terminology.
    all_caps_identifier = (
        any(ch.isalpha() for ch in correct)
        and not any(ch.islower() for ch in correct)
    )
    if not all_caps_identifier:
        try:
            from terminology import TerminologyEngine
            engine = TerminologyEngine()
            known = list(engine.protected_terms) + list(engine.glossary.keys())
            if correct.casefold() not in {str(term).casefold() for term in known}:
                return False
        except Exception:
            return False
    compact_left = re.sub(r"[^a-z0-9]", "", heard.casefold())
    compact_right = re.sub(r"[^a-z0-9]", "", correct.casefold())
    return bool(compact_left and compact_right and
                SequenceMatcher(a=compact_left, b=compact_right).ratio() >= 0.4)


def company_context_cues(source: str) -> list[str]:
    """Conservative evidence for a Korean homograph being an organization.

    ``에서``/``측`` immediately attached to a noun are useful organization
    grammar in meeting speech.  They are recorded as evidence only; this
    function never performs a translation or activates a global rule.
    """
    text = _normalise(source)
    cues = [cue for cue in _COMPANY_CONTEXT_CUES if cue in text]
    if has_configured_counterparty_particle(text):
        cues.append("counterparty_organization_particle")
    return list(dict.fromkeys(cues))


def _candidate_path() -> Path:
    from terminology import local_correction_candidates_path
    return Path(local_correction_candidates_path())


def _tm_path() -> Path:
    from terminology import local_approved_translation_memory_path
    return Path(local_approved_translation_memory_path())


def _record_candidate(candidate: dict[str, Any]) -> None:
    path = _candidate_path()
    try:
        source = path.open("r", encoding="utf-8")
    except OSError:
        data = {"version": 1, "candidates": []}
    else:
        with source:
            # An isolation refusal must abort this transaction, never become
            # an empty-store fallback followed by a write to the owner path.
            refuse_isolated_owner_glossary(source)
            try:
                data = json.load(source)
            except (OSError, ValueError):
                data = {"version": 1, "candidates": []}
    rows = data.get("candidates") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        rows = []
    if not any(isinstance(row, dict) and row.get("id") == candidate["id"] for row in rows):
        rows.append(candidate)
        _atomic_json(path, {"version": 1, "candidates": rows[-500:]})


def _approve_exact_tm(source: str, target: str, direction: str,
                      provenance: dict[str, Any]) -> bool:
    if direction not in ("ko-en", "en-ko") or not source or not target:
        return False
    with _TM_WRITE_LOCK:
        path = _tm_path()
        from session_recovery import _journal_file_lock

        path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic replace alone cannot protect a read/modify/write transaction
        # from another sidecar process. Keep the stable sibling lock through
        # both the strict read and durable replacement, as journal writers do.
        with _journal_file_lock(str(path)):
            rows = _read_jsonl(path, strict=True)
            key = (direction, source.casefold(), target.casefold())
            approved = {
                "direction": direction,
                "src": source,
                "ref": target,
                "evidence_class": "human_verified",
                "human_verified": True,
                "status": "approved",
                "approval_scope": "exact_sentence_only",
                "fuzzy_eligible": False,
                "provenance": provenance,
            }
            order = manual_correction_order(provenance)
            for index, row in enumerate(rows):
                if (row.get("human_verified") is not True or row.get("status") != "approved"
                        or (row.get("direction"), _normalise(row.get("src")).casefold(),
                            _normalise(row.get("ref")).casefold()) != key):
                    continue
                prior = row.get("provenance")
                prior_order = manual_correction_order(prior)
                if order is None or (prior_order is not None and order <= prior_order):
                    _retention_rows(path, max_bytes=64 * 1024 * 1024, max_rows=250000,
                                    max_value_bytes=1024 * 1024, durable=True)
                    return False
                if isinstance(prior, dict) and prior.get("kind") == "manual_transcript_correction":
                    # A fresh reapproval can return to earlier wording. Older
                    # retries cannot change this pair's saved precedence.
                    rows[index] = {**row, "ref": target, "provenance": provenance}
                    _atomic_jsonl(path, rows)
                    return True
            _atomic_jsonl(path, rows + [approved])
            return True


def _provenance(session_dir: str, correction: dict, original: dict) -> dict:
    provenance = {
        "kind": "manual_transcript_correction",
        "error_side": correction.get("error_side"),
        "session_id": Path(session_dir).name,
        "utt_id": str(correction.get("utt_id") or ""),
        "correction_ts": correction.get("ts"),
        "original_asr_sha256": hashlib.sha256(
            _normalise(original.get("asr_text")).encode("utf-8")).hexdigest(),
        "original_mt_sha256": hashlib.sha256(
            _normalise(original.get("mt_text")).encode("utf-8")).hexdigest(),
    }
    if "ts_unix" in correction:
        provenance["correction_ts_unix"] = correction["ts_unix"]
    if "revision" in correction:
        provenance["correction_revision"] = correction["revision"]
    return provenance


def retry_personal_translation_learning(session_dir: str, correction: dict[str, Any]) -> None:
    """Replay only explicit exact-TM evidence, never reactivate ASR rules."""
    if correction.get("error_side") not in ("mt", "both", "none"):
        return
    original = _utterance(session_dir, str(correction.get("utt_id") or ""))
    if original is None:
        return
    source = (_normalise(correction.get("corrected_asr"))
              if correction["error_side"] in ("both", "none")
              else _normalise(original.get("asr_text")))
    _approve_exact_tm(source, _normalise(correction.get("corrected_mt")),
                      str(original.get("direction") or ""),
                      _provenance(session_dir, correction, original))


def _retention_rows(path: Path, *, max_bytes: int, max_rows: int, max_value_bytes: int,
                    durable: bool = False) -> list[dict]:
    try:
        initial = path.lstat()
        if not stat.S_ISREG(initial.st_mode) or initial.st_nlink != 1:
            raise ValueError("personal correction input is not a private regular file")
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return []
    with os.fdopen(descriptor, "rb") as source:
        refuse_isolated_owner_glossary(source)
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > max_bytes:
            raise ValueError("personal correction input is not a bounded regular file")
        payload = source.read(max_bytes + 1)
        if durable:
            os.fsync(source.fileno())
            _sync_parent(path)
        after = os.fstat(source.fileno())
    def identity(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    # Windows: a path's st_ctime is the creation time and a handle's the change
    # time, so it cannot be compared across the two views.
    across = slice(-1) if os.name == "nt" else slice(None)
    if (len(payload) > max_bytes or identity(initial)[across] != identity(before)[across]
            or identity(before) != identity(after)
            or identity(after)[across] != identity(path.lstat())[across]):
        raise ValueError("personal correction input changed during preflight")
    rows = []
    for line in payload.splitlines():
        if not line.strip():
            continue
        if len(line) > max_value_bytes or len(rows) >= max_rows:
            raise ValueError("personal correction input exceeds the existing shared-store budget")
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("personal correction input is not an object")
        rows.append(row)
    return rows


def require_personal_translation_retained(session_dir: str, *, durable: bool = False,
                                          **budgets: int) -> None:
    """Read-only purge prerequisite using existing explicit personal stores."""
    with _TM_WRITE_LOCK:
        _require_personal_translation_retained(session_dir, durable=durable, **budgets)


def retain_saved_archive_correction(session_dir: str, row_id: str, **budgets: int) -> dict:
    """Retain an exact native-saved verdict without appending another edit."""
    rows = _retention_rows(Path(session_dir) / "corrections.jsonl", **budgets)
    matches = [row for row in rows if row.get("row_id") == row_id]
    if len(matches) != 1 or not isinstance(matches[0].get("utt_id"), str):
        raise ValueError("saved archive correction could not be uniquely verified")
    row = matches[0]
    retry_personal_translation_learning(session_dir, row)
    return row


def _require_personal_translation_retained(session_dir: str, *, durable: bool,
                                          **budgets: int) -> None:
    directory = Path(session_dir)
    if directory.is_symlink() or not directory.is_dir():
        return  # Purge only unlinks a session-directory alias.
    translations = [row for row in _retention_rows(directory / "corrections.jsonl", **budgets)
                    if row.get("utt_id") and row.get("error_side") in ("mt", "both", "none")]
    if not translations:
        return
    originals = {str(row.get("id") or row.get("utt_id") or ""): row
                 for row in _retention_rows(directory / "utterances.jsonl", **budgets)}
    retained = {
        (row.get("direction"), _normalise(row.get("src")).casefold(), _normalise(row.get("ref")).casefold())
        for row in _retention_rows(_tm_path(), durable=durable, **budgets)
        if row.get("human_verified") is True and row.get("status") == "approved"
    }
    for correction in translations:
        original = originals.get(str(correction["utt_id"]))
        if original is None:
            raise ValueError("personal correction source evidence is unavailable")
        source = (_normalise(correction.get("corrected_asr"))
                  if correction["error_side"] in ("both", "none")
                  else _normalise(original.get("asr_text")))
        target = _normalise(correction.get("corrected_mt"))
        key = (original.get("direction"), source.casefold(), target.casefold())
        if not source or not target or key not in retained:
            raise ValueError("personal correction retention incomplete; retry saved corrections before deleting")


def learn_from_correction(session_dir: str, correction: dict[str, Any]) -> dict[str, Any]:
    """Learn conservatively after the correction row itself is durable.

    Failures are intentionally handled by the caller: optional learning must
    never make a valid transcript correction appear unsaved.
    """
    utt_id = str(correction.get("utt_id") or "")
    original = _utterance(session_dir, utt_id)
    if original is None:
        return {"asr": "no_utterance", "tm": "no_utterance"}
    provenance = _provenance(session_dir, correction, original)
    outcome = {"asr": "not_applicable", "tm": "not_applicable"}
    side = correction.get("error_side")

    if side in ("asr", "both"):
        inferred = infer_single_replacement(
            _normalise(original.get("asr_text")),
            _normalise(correction.get("corrected_asr")),
        )
        if inferred:
            heard, correct = inferred
            lang = original.get("lang") if original.get("lang") in ("ko", "en") else "any"
            candidate_id = hashlib.sha256(
                f"{lang}\0{heard}\0{correct}\0{utt_id}".encode("utf-8")
            ).hexdigest()[:20]
            safe = _safe_entity_rewrite(heard, correct)
            candidate = {
                "id": candidate_id, "kind": "asr_rewrite",
                "from": heard, "to": correct, "lang": lang,
                "status": "auto_activated" if safe else "pending_review",
                "enabled": safe, "human_verified": True,
                "scope": "literal_whole_token", "provenance": provenance,
            }
            if safe:
                from terminology import add_local_dictionary_correction
                add_local_dictionary_correction(
                    heard, correct, lang, proper_noun=True, provenance=provenance
                )
                outcome["asr"] = "activated_entity"
            else:
                outcome["asr"] = "candidate_only"
            _record_candidate(candidate)
        else:
            outcome["asr"] = "not_a_safe_single_span"

    if side in ("mt", "both", "none"):
        source = (_normalise(correction.get("corrected_asr")) if side in ("both", "none")
                  else _normalise(original.get("asr_text")))
        target = _normalise(correction.get("corrected_mt"))
        direction = str(original.get("direction") or "")
        outcome["tm"] = ("approved_exact" if _approve_exact_tm(
            source, target, direction, provenance) else "unchanged")

        # Keep a semantic/entity hypothesis for later review, but never turn it
        # into a global glossary rule. For proper names with homographs,
        # the exact corrected sentence works immediately; generalized homograph
        # handling waits for repeated evidence or an explicit future UI choice.
        mt_diff = infer_single_replacement(
            _normalise(original.get("mt_text")), target
        )
        if mt_diff:
            old_target, new_target = mt_diff
            candidate_id = hashlib.sha256(
                f"mt\0{source}\0{old_target}\0{new_target}".encode("utf-8")
            ).hexdigest()[:20]
            _record_candidate({
                "id": candidate_id, "kind": "contextual_mt_entity",
                "source_context": source, "old_target": old_target,
                "new_target": new_target, "direction": direction,
                "status": "pending_review", "enabled": False,
                "human_verified": True,
                "activation_policy": "context_required_never_global",
                "context_cues": company_context_cues(source),
                "provenance": provenance,
            })
    return outcome
