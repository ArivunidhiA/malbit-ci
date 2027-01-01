"""
3-layer terminology engine: protect → translate → restore.
Prevents manufacturing terms from being garbled during translation.
"""

import json
import re
import os
import hashlib
import tempfile
import threading
import unicodedata
import uuid
from datetime import datetime, timezone
from functools import cached_property, lru_cache
from glossary_engine import compile_glossary
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping

from malbit_config import glossary_override
from layer_a import preserves_name_facts, spelled_part_ids

import effective_glossary
import enterprise_policy
from glossary_manifest import verify_glossary, verify_glossary_bytes
from startup_context import get_startup_context
from platform_paths import application_data_override, refuse_isolated_owner_glossary, refuse_isolated_owner_path
from managed_glossary import (
    load_optional as load_managed_glossary,
    verify_package_bytes as verify_managed_glossary_bytes,
)

GLOSSARY_DIR = os.path.join(os.path.dirname(__file__), "..", "glossary")

# Only explicit marking cues establish that a word is printed verbatim.
_LITERAL_MARK_RE = re.compile(
    r"\b(?i:marked|labelled|labeled|stamped)(?:\s+(?i:as))?\s+"
    r"[\"'“‘]?(?P<label>[A-Z][A-Z0-9_/-]{1,63})(?![\w/-])"
)


def _base_glossary_dir() -> str:
    """Resolve the signed, non-private base glossary.

    Release builds stage it at Resources/glossary. Development keeps the
    historical repository sibling so existing contributor workflows remain
    usable without a packaged bundle.
    """
    startup = get_startup_context()
    explicit = startup.base_glossary_dir
    if explicit:
        return explicit
    resource_dir = startup.resource_dir
    if resource_dir:
        return os.path.join(resource_dir, "glossary")
    return GLOSSARY_DIR


def _override_glossary_dir() -> str:
    """Resolve machine-private glossary overrides outside the app bundle."""
    explicit = glossary_override()
    if explicit:
        return explicit
    app_support = application_data_override()
    if app_support:
        return os.path.join(app_support, "glossary")
    # Development/backward-compatible fallback. Production always receives
    # its application-support path from the owned launcher.
    return _base_glossary_dir()


def verify_production_base_glossary() -> dict[str, Any] | None:
    """Fail startup when packaged base-glossary bytes differ from the manifest.

    The release builders verify their staging directory before they package it,
    but production must repeat that check against the *installed* resources.
    Otherwise a missing or modified file could pass the build gate and be
    accepted after installation. Development deliberately remains permissive.
    """
    if os.environ.get("MALBIT_PRODUCTION") != "1":
        return None
    result = verify_glossary(Path(_base_glossary_dir()))
    if not result["valid"]:
        reasons = ", ".join(result["invalid_reasons"]) or "unknown"
        raise RuntimeError(
            f"required base glossary failed integrity verification: {reasons}"
        )
    return result


def _captured_json(
    bundle: effective_glossary.CapturedGlossaryBundle,
    role: str,
    expected_type: type,
    default: Any,
    *,
    optional: bool = False,
) -> Any:
    body = bundle.source(role)
    if body is None:
        if optional:
            return default
        raise RuntimeError(f"required captured glossary source is missing: {role}")
    try:
        value = json.loads(body)
    except (UnicodeError, json.JSONDecodeError) as error:
        if optional:
            return default
        raise RuntimeError(f"required captured glossary source is invalid: {role}") from error
    if not isinstance(value, expected_type):
        if optional:
            return default
        raise RuntimeError(f"required captured glossary source has wrong type: {role}")
    return value


def _captured_managed_glossary(
    bundle: effective_glossary.CapturedGlossaryBundle,
) -> dict[str, Any] | None:
    envelope = bundle.source("managed_envelope")
    signature = bundle.source("managed_signature")
    if envelope is None and signature is None:
        return None
    if envelope is None or signature is None:
        raise RuntimeError("managed glossary package is incomplete")
    policy_body = bundle.source("managed_trust_policy")
    if policy_body is None:
        raise RuntimeError(
            "managed glossary package is present without an administrator trust root"
        )
    try:
        trust = enterprise_policy.parse_bytes(policy_body).get("managed_glossary")
    except RuntimeError as error:
        raise RuntimeError("administrator policy for managed glossary is invalid") from error
    if not isinstance(trust, dict):
        raise RuntimeError(
            "managed glossary package is present without an administrator trust root"
        )
    return verify_managed_glossary_bytes(envelope, signature, trust)


def _load_base_json(filename: str, expected_type: type, default):
    path = os.path.join(_base_glossary_dir(), filename)
    try:
        refuse_isolated_owner_path(path)
        with open(path, "r", encoding="utf-8") as f:
            refuse_isolated_owner_glossary(f)
            data = json.load(f)
    except (OSError, ValueError) as error:
        if os.environ.get("MALBIT_PRODUCTION") == "1":
            raise RuntimeError(f"required base glossary is unavailable: {path}: {error}") from error
        return default
    if not isinstance(data, expected_type):
        if os.environ.get("MALBIT_PRODUCTION") == "1":
            raise RuntimeError(
                f"required base glossary has the wrong JSON type: {path}"
            )
        return default
    return data


# Token boundary that treats ASCII letters/digits as "word" characters but NOT
# Korean syllables, whitespace, or punctuation. This is what lets a 3-letter
# abbreviation like "FEA" match standalone (e.g. "PPAP점검" in spaceless Korean,
# or " FEA ") without matching inside an ordinary English word ("feature").
_LEFT_BOUND = r"(?<![A-Za-z0-9])"
_RIGHT_BOUND = r"(?![A-Za-z0-9])"

def _is_upper_abbrev(term: str) -> bool:
    """True for all-caps abbreviations (PPAP, FEA, GR&R, ISO 9001).

    These must match case-SENSITIVELY so "DOE"/"FEA" never match inside common
    words like "Does"/"feature". Mixed-case terms ("Cpk", "Run@Rate", "Tier 1")
    and lowercase glossary phrases stay case-insensitive.
    """
    return any(c.isupper() for c in term) and not any(c.islower() for c in term)


@lru_cache(maxsize=16384)
def _compile_term(term: str, *, saved_name: bool = False) -> "re.Pattern":
    """Compile a boundary-anchored matcher for a glossary/protected term.

    Uppercase abbreviations are case-sensitive; everything else (mixed-case
    abbreviations, lowercase English phrases, Korean terms) is case-insensitive.
    ASCII-alnum boundaries preserve matching inside spaceless Korean text where
    abbreviations appear as ASCII islands. Korean-leading terms also require
    a non-Hangul left edge to avoid matching inside longer Korean words.
    """
    flags = 0 if not saved_name and _is_upper_abbrev(term) else re.IGNORECASE
    left_bound = _LEFT_BOUND
    right_bound = _RIGHT_BOUND
    if term and "가" <= term[0] <= "힣":
        left_bound += r"(?<![가-힣])"
    if term and "가" <= term[-1] <= "힣":
        # Match the noun, leaving its grammatical suffix outside the tag.
        # Require the suffix to end too: 하고싶다 is not the particle 하고.
        suffix = "에서|으로|하고|까지|부터|입니다|됩니다|합니다|은|는|이|가|을|를|에|도|만|와|과|의"
        if saved_name:
            suffix = f"(?:님)?(?:{suffix}|께서는|께서|께|에게|한테)?"
        else:
            suffix = f"(?:{suffix})?"
        right_bound += rf"(?={suffix}(?![가-힣]))"
    return re.compile(left_bound + re.escape(term) + right_bound, flags)


def _dedup(seq):
    seen = set()
    out = []
    for item in seq:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _freeze(value: Any) -> Any:
    """Recursively detach and freeze snapshot-owned structured values."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    """Return a detached JSON-compatible form of a frozen snapshot value."""
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_thaw(item) for item in value)
    return value


# --- 2026-08-06 audit (F-4): the live correction flywheel -------------------
#
# Until now, teaching this product a new term meant opening a JSON file in an
# editor and restarting the sidecar mid-workday, so in practice nobody ever
# did. `add_local_protected_term` is the runtime intake the HUD's tap-to-
# correct affordance writes through; `reload_glossary` (protocol_handlers)
# then republishes the snapshot and the very next utterance is protected.
#
# It writes ONLY to a machine-local file in the override directory, never to
# the signed base bundle: `glossary/protected_terms.json` is byte-pinned in
# base-glossary-manifest.v1.json and production re-verifies it at startup
# (verify_production_base_glossary), so a runtime append there would brick the
# installed app. The local file is invisible to the manifest.
#
# Deliberately confined to the PASS-THROUGH list, and nothing else. A
# protected term can only make a term survive translation verbatim — protect()
# tags the exact source surface and restore() re-emits the same string — so a
# bad entry degrades a line (an English term shown to a Korean reader) but can
# never make it *say* something the speaker did not. Rewrite rules
# (user_dictionary) and translation targets (domain_glossary) can change
# meaning, so they keep their existing authority model: signed managed
# overrides, or a human editing the tracked file. This is also why
# docs/CONTRACTS.md's `MALBIT_LEARN_ADOPT` rule ("protected_terms /
# domain_glossary stay human-only forever") is upheld rather than bent — every
# entry here comes from a human explicitly confirming one term in the HUD.
LOCAL_PROTECTED_TERMS_FILENAME = "protected_terms.local.json"

# A *term*, not a sentence. Pinning a whole clause as "never translate this"
# would hand the Korean side of the room an untranslated English sentence
# forever, which is exactly the kind of permanent glossary pollution a live
# one-tap affordance makes easy to create by accident.
LIVE_TERM_MIN_LEN = 2
LIVE_TERM_MAX_LEN = 48
LIVE_TERM_MAX_TOKENS = 6
# Every protected term costs a `re.compile` per translation request --
# protect_request() compiles each term on every call and nothing caches the
# compiled patterns on the snapshot. Python's own `re` cache holds 512
# patterns with FIFO eviction, and this workload cycles through all of them in
# order, so once the working set crosses that line the hit rate collapses.
# Measured on the development machine (one protect_request call), against a
# base of 56 unique protected terms + up to 156 glossary sides:
#     +0 local -> 1.7 ms      +150 -> 2.8 ms      +300 ->   3.3 ms
#     +350 local -> 181 ms    +500 -> 156 ms
# A ~100x regression on the per-utterance critical path of a real-time HUD,
# reachable purely by tapping this feature's button often enough. The cap is
# therefore set well BELOW the cliff rather than near it.
LIVE_TERM_MAX_ENTRIES = 200


class LiveTermError(ValueError):
    """A live glossary term was refused. The message is shown to the user."""


def local_protected_terms_path() -> str:
    """The one file this feature owns.

    Deliberately NOT behind a MALBIT_* kill switch. The escape hatch is the
    file itself: it is a single named JSON array at a known machine-local
    path, deleting it restores the signed base list exactly, and the next
    `reload_glossary` picks that up without a restart. A config key would add
    a third place to look for the same answer.
    """
    return os.path.join(_override_glossary_dir(), LOCAL_PROTECTED_TERMS_FILENAME)


def load_local_protected_terms() -> list[str]:
    """Machine-local protected terms added live from the HUD.

    Missing or malformed degrades to empty in EVERY build, including
    production: this file is optional upkeep and must never be able to stop
    the app from starting a meeting.
    """
    try:
        with open(local_protected_terms_path(), "r", encoding="utf-8") as f:
            refuse_isolated_owner_glossary(f)
            data = json.load(f)
    except (FileNotFoundError, OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    # Normalized on the way IN as well as on the way out of the intake: this
    # file stays hand-editable, and a row with stray spaces would compile with
    # those spaces inside the boundary lookarounds and never match anything.
    return [
        unicodedata.normalize("NFC", term).strip()
        for term in data
        if isinstance(term, str) and term.strip()
    ]


def validate_live_term(raw: Any) -> str:
    """Return the normalized term, or raise LiveTermError explaining why not.

    Fail-closed at the door rather than at load time: a rejected term never
    reaches the file, so the engine never has to defend itself against one.
    """
    if not isinstance(raw, str):
        raise LiveTermError("a term must be text")
    term = unicodedata.normalize("NFC", raw).strip()
    if not term:
        raise LiveTermError("a term cannot be empty")
    if any(unicodedata.category(ch) == "Cc" for ch in term):
        raise LiveTermError("a term cannot contain line breaks or control characters")
    # Invariant 3: the protect/restore contract is carried by [[P0]]/[[G0]]
    # placeholder tags. A term containing that syntax would be substituted
    # into the model prompt and could shadow or truncate a real tag, i.e. one
    # UI click could start leaking placeholders into finished translations.
    if "[[" in term or "]]" in term or contains_placeholder_residue(term):
        raise LiveTermError("a term cannot contain placeholder syntax")
    if len(term) < LIVE_TERM_MIN_LEN:
        raise LiveTermError(
            f"a term needs at least {LIVE_TERM_MIN_LEN} characters"
        )
    if len(term) > LIVE_TERM_MAX_LEN:
        raise LiveTermError(
            f"a term cannot be longer than {LIVE_TERM_MAX_LEN} characters"
        )
    if len(term.split()) > LIVE_TERM_MAX_TOKENS:
        raise LiveTermError(
            f"that is a phrase, not a term (max {LIVE_TERM_MAX_TOKENS} words)"
        )
    # Pure punctuation would match everywhere and pin nothing meaningful.
    if not any(ch.isalnum() for ch in term):
        raise LiveTermError("a term needs at least one letter or number")
    return term


def _atomic_write_json(path: str, value: Any) -> None:
    """Replace `path` in one step, never leaving a half-written file behind.

    The engine reads this file on every reload, and a reload can land while a
    meeting is running. A plain open(..., "w") would expose a truncated file
    to a concurrent load; os.replace swaps the inode, so a reader sees either
    the whole previous version or the whole new one.
    """
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", dir=directory
    )
    try:
        try:
            handle = os.fdopen(descriptor, "w", encoding="utf-8")
        except BaseException:
            # fdopen took no ownership of the descriptor, so nothing else will
            # ever close it.
            os.close(descriptor)
            raise
        with handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        # OSError, not just FileNotFoundError: after a successful replace the
        # temp name is already gone, and on any other cleanup failure the
        # original exception is the one worth propagating.
        try:
            os.unlink(temporary)
        except OSError:
            pass


LEGACY_LOCAL_USER_DICT_FILENAME = "user_dictionary.local.json"
LOCAL_USER_DICT_FILENAME = "learned_rewrites.json"
LOCAL_CORRECTION_CANDIDATES_FILENAME = "correction_learning_candidates.local.json"
LOCAL_APPROVED_TM_FILENAME = "approved_translation_memory.local.jsonl"
# Deliberately smaller than LIVE_TERM_MAX_ENTRIES. A protected term is a
# passive guarantee ("never translate this"); a rewrite rule ACTIVELY edits
# what the user is told someone said, so the blast radius of a bad row is much
# larger and the list is kept small enough for a person to review by hand.
LIVE_CORRECTION_MAX_ENTRIES = 100
_LOCAL_DICTIONARY_MUTATION_LOCK = threading.RLock()


def local_user_dictionary_path() -> str:
    """The production-eligible, machine-local ASR-rewrite store.

    It is separate from the historical hand-editable
    ``user_dictionary.local.json``. Production never trusts that legacy file;
    rules in this store are validated again on every load and are writable
    only through the sidecar's user-confirmed commands.
    """
    return os.path.join(_override_glossary_dir(), LOCAL_USER_DICT_FILENAME)


def local_correction_candidates_path() -> str:
    """Reversible, non-active hypotheses mined from explicit corrections."""
    return os.path.join(_override_glossary_dir(), LOCAL_CORRECTION_CANDIDATES_FILENAME)


def local_approved_translation_memory_path() -> str:
    """Exact-sentence TM populated only by explicit manual corrections."""
    return os.path.join(_override_glossary_dir(), LOCAL_APPROVED_TM_FILENAME)


def _live_rule_id(rule: Mapping[str, Any]) -> str:
    body = f"{rule.get('lang', 'any')}\0{rule.get('from', '')}".encode("utf-8")
    return hashlib.sha256(body).hexdigest()[:16]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _validated_local_dictionary_corrections(
    data: object, *, include_disabled: bool
) -> list[dict[str, Any]]:
    rows = data.get("corrections") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        return []
    out: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        heard = row.get("from")
        correct = row.get("to")
        if not isinstance(heard, str) or not isinstance(correct, str):
            continue
        heard = unicodedata.normalize("NFC", heard).strip()
        correct = unicodedata.normalize("NFC", correct).strip()
        if not heard or not correct:
            continue
        if row.get("source") != "user-confirmed":
            continue
        try:
            entry = validate_live_correction(heard, correct, row.get("lang"))
        except LiveTermError:
            continue
        enabled = row.get("enabled") is not False
        if not include_disabled and not enabled:
            continue
        entry.update({
            "id": _live_rule_id(entry),
            "enabled": enabled,
            "source": "user-confirmed",
            "created_at": str(row.get("created_at") or ""),
            "updated_at": str(row.get("updated_at") or ""),
        })
        if row.get("proper_noun") is True:
            entry["proper_noun"] = True
        if isinstance(row.get("provenance"), dict):
            entry["provenance"] = dict(row["provenance"])
        out.append(entry)
    return out


def list_local_dictionary_corrections(*, include_disabled: bool = True) -> list[dict[str, Any]]:
    """Return validated user-confirmed rewrite rules for review or application.

    Missing or malformed degrades to empty in EVERY build for the same reason
    `load_local_protected_terms` does: optional upkeep must never stop a
    meeting from starting. Invalid or forged rows are skipped individually;
    one bad local edit cannot widen a rule or stop startup.
    """
    try:
        with open(local_user_dictionary_path(), "r", encoding="utf-8") as f:
            refuse_isolated_owner_glossary(f)
            data = json.load(f)
    except (FileNotFoundError, OSError, ValueError):
        return []
    return _validated_local_dictionary_corrections(
        data, include_disabled=include_disabled
    )


def _active_local_rule(row: dict[str, Any]) -> dict[str, Any]:
    """Keep unsafe saved names reviewable without teaching them to the decoder."""
    item = {key: row[key] for key in ("from", "to", "lang", "source")}
    if row.get("proper_noun") is True and preserves_name_facts(row["from"], row["to"]):
        item["proper_noun"] = True
    if isinstance(row.get("provenance"), dict):
        item["provenance"] = dict(row["provenance"])
    return item


def load_local_dictionary_corrections() -> list[dict[str, Any]]:
    """Canonical enabled rules consumed by transcript normalization."""
    return [_active_local_rule(row) for row in list_local_dictionary_corrections(include_disabled=False)]


def _load_legacy_local_dictionary_corrections() -> list[dict[str, Any]]:
    """Development-only compatibility for the old hand-editable file."""
    path = os.path.join(_override_glossary_dir(), LEGACY_LOCAL_USER_DICT_FILENAME)
    try:
        with open(path, "r", encoding="utf-8") as f:
            refuse_isolated_owner_glossary(f)
            data = json.load(f)
    except (FileNotFoundError, OSError, ValueError):
        return []
    rows = data.get("corrections") if isinstance(data, dict) else data
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _write_local_dictionary_corrections(rows: list[dict[str, Any]]) -> None:
    _atomic_write_json(local_user_dictionary_path(), {
        "version": 1,
        "corrections": rows,
    })


def delete_local_dictionary_correction(rule_id: Any) -> dict[str, Any]:
    """Delete one visible learned rule by its stable id."""
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise LiveTermError("a learned-rule id is required")
    with _LOCAL_DICTIONARY_MUTATION_LOCK:
        rows = list_local_dictionary_corrections(include_disabled=True)
        kept = [row for row in rows if row["id"] != rule_id]
        if len(kept) == len(rows):
            raise LiveTermError("that learned rule no longer exists")
        _write_local_dictionary_corrections(kept)
    return {"id": rule_id, "deleted": True}


def set_local_dictionary_correction_enabled(
    rule_id: Any, enabled: Any,
) -> dict[str, Any]:
    """Enable or disable one learned rule without losing its provenance."""
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise LiveTermError("a learned-rule id is required")
    if not isinstance(enabled, bool):
        raise LiveTermError("enabled must be true or false")
    with _LOCAL_DICTIONARY_MUTATION_LOCK:
        rows = list_local_dictionary_corrections(include_disabled=True)
        found = False
        now = _utc_now()
        for row in rows:
            if row["id"] == rule_id:
                row["enabled"] = enabled
                row["updated_at"] = now
                found = True
        if not found:
            raise LiveTermError("that learned rule no longer exists")
        _write_local_dictionary_corrections(rows)
    return {"id": rule_id, "enabled": enabled}


def validate_live_correction(
    heard_raw: Any, correct_raw: Any, lang_raw: Any = None
) -> dict[str, Any]:
    """Return a normalized rewrite rule, or raise LiveTermError explaining why not.

    Stricter than `validate_live_term`, because the two do different things. A
    protected term only ever PREVENTS a substitution; a rewrite rule PERFORMS
    one, silently, on text the user will read as a faithful record of what was
    said. Every rule below exists to keep a single mis-tap from quietly
    corrupting meaning:

    * **Literal only.** `glossary/user_dictionary.json` supports `regex: true`
      rows, and two shipped rules use it to bind a mishearing to a
      disambiguating frame. A user-authored rule must never be a regex — a
      stray `.` or `*` would silently match far more than the surface the user
      actually saw, and the failure would be invisible in the transcript.
    * **No self-rewrite.** `heard == correct` is a no-op rule that costs a
      lookup on every utterance forever.
    * **Substring safety.** A one-or-two character `from` (e.g. "가") appears
      inside ordinary Korean words constantly; the shipped corpus only dares
      short surfaces when they are regex-bound to a frame, which is exactly
      what is refused above.
    """
    if not isinstance(heard_raw, str) or not isinstance(correct_raw, str):
        raise LiveTermError("a correction needs both the heard and the correct text")
    heard = unicodedata.normalize("NFC", heard_raw).strip()
    correct = unicodedata.normalize("NFC", correct_raw).strip()
    if not heard or not correct:
        raise LiveTermError("a correction cannot be empty")
    for value in (heard, correct):
        if any(unicodedata.category(ch) == "Cc" for ch in value):
            raise LiveTermError(
                "a correction cannot contain line breaks or control characters"
            )
        if "[[" in value or "]]" in value or contains_placeholder_residue(value):
            raise LiveTermError("a correction cannot contain placeholder syntax")
        if len(value) > LIVE_TERM_MAX_LEN:
            raise LiveTermError(
                f"a correction cannot be longer than {LIVE_TERM_MAX_LEN} characters"
            )
        if len(value.split()) > LIVE_TERM_MAX_TOKENS:
            raise LiveTermError(
                f"that is a phrase, not a term (max {LIVE_TERM_MAX_TOKENS} words)"
            )
    if len(heard) < LIVE_TERM_MIN_LEN:
        raise LiveTermError(
            f"the heard text needs at least {LIVE_TERM_MIN_LEN} characters"
        )
    if not any(ch.isalnum() for ch in heard) or not any(
        ch.isalnum() for ch in correct
    ):
        raise LiveTermError("a correction needs at least one letter or number")
    if heard == correct:
        raise LiveTermError("that is already what the transcript says")
    if any(ch in heard for ch in r".^$*+?[]{}()|\\"):
        raise LiveTermError(
            "the heard text cannot contain pattern characters"
        )
    lang = lang_raw if lang_raw in ("ko", "en", "any") else "any"
    return {"from": heard, "to": correct, "lang": lang, "source": "live-correction"}


def add_local_dictionary_corrections(
    corrections: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Validate and publish one complete group of user-confirmed rewrites.

    Rows use ``from``/``to``/``lang`` and optional ``proper_noun``/``provenance``.
    Explicit ``proper_noun=False`` refuses inherited name authority; omitting
    that field preserves the historical single-rule metadata behavior.
    Validation, capacity and authority refusals precede the one atomic publish.
    """
    prepared = []
    keys = set()
    for item in corrections:
        if not isinstance(item, Mapping):
            raise LiveTermError("a correction must be an object")
        rule = validate_live_correction(item.get("from"), item.get("to"), item.get("lang"))
        key = (rule["from"], rule["lang"])
        if key in keys:
            raise LiveTermError("a correction batch repeats the same heard text and language")
        keys.add(key)
        authority = item.get("proper_noun")
        if "proper_noun" in item and not isinstance(authority, bool):
            raise LiveTermError("proper_noun must be true or false")
        provenance = item.get("provenance")
        if provenance is not None and not isinstance(provenance, Mapping):
            raise LiveTermError("correction provenance must be an object")
        prepared.append((rule, authority, dict(provenance) if provenance else None))

    with _LOCAL_DICTIONARY_MUTATION_LOCK:
        # Never write an unsigned override into the signed bundle itself.
        if os.environ.get("MALBIT_PRODUCTION") == "1" and os.path.realpath(
            _override_glossary_dir()
        ) == os.path.realpath(_base_glossary_dir()):
            raise LiveTermError("this install has no private glossary location to write to")
        existing = list_local_dictionary_corrections(include_disabled=True)
        existing_keys = {(row["from"], row.get("lang", "any")) for row in existing}
        new_keys = keys - existing_keys
        if new_keys and len(existing) + len(new_keys) > LIVE_CORRECTION_MAX_ENTRIES:
            raise LiveTermError(
                f"the local correction list is full ({LIVE_CORRECTION_MAX_ENTRIES} rules)"
            )
        for rule, authority, _ in prepared:
            if authority is False and any(
                row["from"] == rule["from"] and row.get("lang", "any") == rule["lang"]
                and row.get("proper_noun") is True for row in existing
            ):
                raise LiveTermError(
                    "an existing proper-name correction needs review before this spelling decision"
                )

        rows = [dict(row) for row in existing]
        outcomes = []
        changed = False
        now = _utc_now()
        for rule, authority, provenance in prepared:
            row = next((row for row in rows if row["from"] == rule["from"]
                        and row.get("lang", "any") == rule["lang"]), None)
            if row is not None and row["to"] == rule["to"]:
                was_disabled = not row["enabled"]
                metadata_changed = False
                if authority is True and row.get("proper_noun") is not True:
                    row["proper_noun"] = True
                    metadata_changed = True
                if provenance and row.get("provenance") != provenance:
                    row["provenance"] = provenance
                    metadata_changed = True
                if was_disabled or metadata_changed:
                    row["enabled"] = True
                    row["updated_at"] = now
                    changed = True
                added, reason = False, "re_enabled" if was_disabled else "already_known"
            elif row is not None:
                row.update(to=rule["to"], enabled=True, source="user-confirmed", updated_at=now)
                if authority is True:
                    row["proper_noun"] = True
                if provenance:
                    row["provenance"] = provenance
                changed = True
                added, reason = True, "updated"
            else:
                stored = dict(rule)
                stored.update(id=_live_rule_id(rule), enabled=True, source="user-confirmed",
                              created_at=now, updated_at=now)
                if authority is True:
                    stored["proper_noun"] = True
                if provenance:
                    stored["provenance"] = provenance
                rows.append(stored)
                changed = True
                added, reason = True, "added"
            outcomes.append({"heard": rule["from"], "correct": rule["to"],
                             "added": added, "reason": reason})
        if changed:
            _write_local_dictionary_corrections(rows)
        return outcomes


def add_local_dictionary_correction(
    heard: Any, correct: Any, lang: Any = None, *,
    proper_noun: bool = False, provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Append or update ONE user-confirmed ASR rewrite in the machine-local file.

    This is the write half of the "you corrected it once, stop mishearing it"
    loop. It is deliberately a DIFFERENT file and a different validator from
    `add_local_protected_term`: protecting "DemoSupplier" stops it being translated,
    but it does nothing about Whisper hearing "INCEE" in the first place, and
    that mishearing is what the user actually saw.

    Returns ``{"heard", "correct", "added", "reason"}``. ``added=False`` with
    ``reason="already_known"`` is a success — the rule the user asked for is
    already in force. Re-correcting the same surface to a NEW target replaces
    the old row (``reason="updated"``) rather than appending a second,
    contradictory rule; last correction wins, because the user is the
    authority on what they said.

    Owner decision D-8 authorizes these user-confirmed rewrites in production
    through this dedicated store. Every row is validated at write and load,
    carries timestamps and a stable id, can be reviewed/disabled/deleted, and
    lives under Application Support rather than inside the signed bundle.
    The default preserves existing proper-name metadata; an explicit False in
    the batch API instead refuses inherited authority before publication.
    """
    rule = {"from": heard, "to": correct, "lang": lang}
    if proper_noun:
        rule["proper_noun"] = True
    if provenance:
        rule["provenance"] = provenance
    return add_local_dictionary_corrections([rule])[0]


def add_local_protected_term(raw: Any) -> dict[str, Any]:
    """Validate and append one protected term to the machine-local override.

    Returns ``{"term", "added", "reason"}``. ``added=False`` with
    ``reason="already_protected"`` is a success, not an error: the user asked
    for a guarantee that already holds. Raises LiveTermError for anything the
    engine must not be asked to carry.
    """
    term = validate_live_term(raw)
    # A term written here becomes part of the packaged bundle's own directory
    # when the launcher fails to supply an Application Support path
    # (supervisor.rs passes application_support_dir().unwrap_or_default(), and
    # an empty string reads as "unset" here). In a signed build that would add
    # an unsigned file under Contents/Resources and break the bundle's
    # signature seal, so refuse instead. Development deliberately keeps the
    # repository `glossary/` fallback -- it is the documented contributor
    # convenience, and nothing there is signed.
    if os.environ.get("MALBIT_PRODUCTION") == "1" and os.path.realpath(
        _override_glossary_dir()
    ) == os.path.realpath(_base_glossary_dir()):
        raise LiveTermError(
            "this install has no private glossary location to write to"
        )
    existing_base = _load_base_json("protected_terms.json", list, [])
    base_terms = [t for t in existing_base if isinstance(t, str)]
    local_terms = load_local_protected_terms()
    # "Already protected" has to mean what the ENGINE means, not what string
    # equality means. _compile_term matches all-caps abbreviations
    # case-SENSITIVELY (so "DOE" never fires inside "Does") and everything
    # else case-insensitively -- and all-caps abbreviations are most of the
    # base list. A casefold() comparison here told a user typing the lowercase
    # surface they actually saw in the transcript ("ppap") that it was already
    # guaranteed, while protect() went on ignoring it: a protected term
    # silently not protected, which is invariant 4 inverted. Asking each
    # existing term's own compiled pattern whether it covers this surface is
    # the same question protect() will ask.
    if any(_compile_term(known).fullmatch(term) for known in base_terms + local_terms):
        return {"term": term, "added": False, "reason": "already_protected"}
    if len(local_terms) >= LIVE_TERM_MAX_ENTRIES:
        raise LiveTermError(
            f"the local term list is full ({LIVE_TERM_MAX_ENTRIES} terms)"
        )
    _atomic_write_json(local_protected_terms_path(), local_terms + [term])
    return {"term": term, "added": True, "reason": "added"}


def load_protected_terms() -> list[str]:
    # 2026-08-06 audit (F-4): base (signed, manifest-pinned) first, then the
    # machine-local additions the HUD writes.
    #
    # Deliberately NOT deduplicated here. The base file carries "FMEA" twice
    # and the manifest pins that count at 57; collapsing it would silently
    # move a signed-artifact invariant to satisfy a cosmetic preference.
    # sorted_protected_terms() already dedups (and sorts longest-first)
    # immediately before anything is matched, which is where it matters.
    base = _load_base_json("protected_terms.json", list, [])
    return list(base) + load_local_protected_terms()


LOCAL_DOMAIN_GLOSSARY_FILENAME = "domain_glossary.local.json"
LOCAL_KO_ONLY_GLOSSARY_FILENAME = "source_side_ko_only.local.json"
_LOCAL_DOMAIN_WRITE_LOCK = threading.RLock()
# Plan 14 (2026-08-19/20, self-learning glossary, WP-G4): re-measured rather
# than assumed the LIVE_TERM_MAX_ENTRIES cliff transfers unchanged, per this
# WP's own acceptance criterion -- a domain_glossary entry is COSTLIER than a
# protected term (protect_request() compiles TWO patterns per entry, English
# and Korean, against one for a protected term), and the real numbers show
# it: base (91) + local protect_request() cost, measured on the development
# machine --
#     +0 local -> 0.8ms   +100 -> 1.7ms  (191 total)
#     +150 -> 94.3ms  (241 total)  +200 -> 113.8ms  +350 -> 172.3ms
# a cliff between 191 and 241 TOTAL entries -- earlier and steeper than
# protected_terms' own +350->181ms cliff. 100 local (191 total) sits
# comfortably below it, matching this codebase's own established convention
# of capping well under a measured cliff rather than near it.
LIVE_DOMAIN_ENTRY_MAX_ENTRIES = 100


def local_domain_glossary_path() -> str:
    return os.path.join(_override_glossary_dir(), LOCAL_DOMAIN_GLOSSARY_FILENAME)


def load_local_domain_glossary() -> dict[str, str]:
    """Machine-local bilingual pairs added live from the HUD (WP-G4/G5).

    Missing or malformed degrades to empty in EVERY build, same convention as
    load_local_protected_terms: this file is optional upkeep and must never
    be able to stop the app from starting a meeting.
    """
    try:
        with open(local_domain_glossary_path(), "r", encoding="utf-8") as f:
            refuse_isolated_owner_glossary(f)
            data = json.load(f)
    except (FileNotFoundError, OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, str] = {}
    for key, value in data.items():
        if not (isinstance(key, str) and isinstance(value, str)):
            continue
        k = unicodedata.normalize("NFC", key).strip()
        v = unicodedata.normalize("NFC", value).strip()
        if k and v:
            out[k] = v
    return out


def local_ko_only_glossary_path() -> str:
    return os.path.join(_override_glossary_dir(), LOCAL_KO_ONLY_GLOSSARY_FILENAME)


def _normalized_ko_only_pairs(data: Any, *, for_write: bool = False) -> dict[str, str]:
    def invalid():
        if for_write:
            raise LiveTermError("the local Korean-recognition glossary is invalid")
        return {}

    if not isinstance(data, dict):
        return invalid()
    pairs = {}
    korean_targets = {}
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, str):
            return invalid()
        english = unicodedata.normalize("NFC", key).strip()
        korean = unicodedata.normalize("NFC", value).strip()
        if not english or not korean:
            return invalid()
        if (english in pairs and pairs[english] != korean
                or korean.casefold() in korean_targets
                and korean_targets[korean.casefold()] != english.casefold()):
            return invalid()
        pairs[english] = korean
        korean_targets[korean.casefold()] = english.casefold()
    return pairs


def load_local_ko_only_glossary(*, for_write: bool = False) -> dict[str, str]:
    """Pairs and their KO-only restriction share one optional atomic source."""
    try:
        path = local_ko_only_glossary_path()
        if os.name == "nt":
            from effective_glossary_windows import WindowsGlossaryError, read_optional_source

            try:
                raw = read_optional_source(path, effective_glossary.MAX_SOURCE_BYTES)
            except (WindowsGlossaryError, OSError) as error:
                raise ValueError("native glossary source refused") from error
            if raw is None:
                return {}
        else:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                source = os.fdopen(descriptor, "rb")
            except BaseException:
                os.close(descriptor)
                raise
            with source:
                refuse_isolated_owner_glossary(source)
                raw = source.read(effective_glossary.MAX_SOURCE_BYTES + 1)
        if len(raw) > effective_glossary.MAX_SOURCE_BYTES:
            raise ValueError("local source bound")
        data = json.loads(raw)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        if for_write:
            raise LiveTermError("the local Korean-recognition glossary is invalid") from error
        return {}
    return _normalized_ko_only_pairs(data, for_write=for_write)


def load_domain_glossary() -> dict[str, str]:
    # Plan 14 WP-G4: base (signed, manifest-pinned) first, then the
    # machine-local pairs the HUD writes -- the SAME base+local shape
    # load_protected_terms() already uses, and deliberately NOT the
    # `_merge_local_glossary_override()` path user_vocabulary.json uses:
    # that function only merges its plain-JSON branch in non-production
    # builds (production accepts only a signed, administrator-authenticated
    # "managed" package there, see its own docstring) -- a domain_glossary
    # entry written by add_local_domain_glossary_entry() below would
    # silently never be read back in a real signed build, which fails this
    # plan's own acceptance criterion ("a learned bilingual pair round-trips
    # ... exactly like a base-file entry does"). protected_terms and
    # user_dictionary rewrite rules already get this same always-loaded
    # treatment (decision D-8); domain_glossary is the third human-confirmed
    # local-override category and follows the identical, already-established
    # pattern rather than the company-managed-override one.
    base = _load_base_json("domain_glossary.json", dict, {})
    local = load_local_domain_glossary()
    ko_only = load_local_ko_only_glossary()
    if not local and not ko_only:
        return base
    merged = dict(base)
    merged.update(local)
    merged.update(ko_only)
    return merged


def validate_live_domain_entry(english_raw: Any, korean_raw: Any) -> tuple[str, str]:
    """Return (english, korean) normalized, or raise LiveTermError.

    Reuses validate_live_term's own length/token/NFC-normalization bounds
    (§5) independently on both sides -- a bilingual pair is two terms, not
    one -- plus one domain_glossary-specific rule: the English side must not
    already be a source-side KO-only policy key (`load_source_side_ko_only()`).
    The base file names English homographs/slang-glosses ("die") whose
    everyday English meaning must never be overwritten by a KO->EN-only
    domain rendering; a newly-learned entry has to respect the same policy a
    human-curated base entry already does. Local recognition-only pairs keep
    the same restriction when a bidirectional writer is used later.
    """
    if not isinstance(english_raw, str) or not isinstance(korean_raw, str):
        raise LiveTermError("a domain glossary entry needs both an English and a Korean side")
    english = validate_live_term(english_raw)
    korean = validate_live_term(korean_raw)
    if english.casefold() in load_source_side_ko_only():
        raise LiveTermError(
            f"{english!r} is reserved (recognized ko-en only, never injected en-ko)"
        )
    return english, korean


def add_local_domain_glossary_entry(english_raw: Any, korean_raw: Any) -> dict[str, Any]:
    """Serialize local pair mutations and their shared cap within this process."""
    with _LOCAL_DOMAIN_WRITE_LOCK:
        return _add_local_domain_glossary_entry(english_raw, korean_raw)


def _add_local_domain_glossary_entry(english_raw: Any, korean_raw: Any) -> dict[str, Any]:
    """Validate and append one bilingual pair to the machine-local override.

    Returns ``{"english", "korean", "added", "reason"}``. ``added=False``
    with ``reason="already_present"`` is a success, not an error: an entry
    whose English side already matches an existing base or local entry (by
    the same _compile_term() fullmatch test add_local_protected_term uses,
    §5) is already covered. Raises LiveTermError for anything the engine
    must not be asked to carry.
    """
    english, korean = validate_live_domain_entry(english_raw, korean_raw)
    # Same bundle-seal guard as add_local_protected_term/
    # add_local_dictionary_correction: never write an unsigned file into a
    # signed bundle's own Resources directory.
    if os.environ.get("MALBIT_PRODUCTION") == "1" and os.path.realpath(
        _override_glossary_dir()
    ) == os.path.realpath(_base_glossary_dir()):
        raise LiveTermError(
            "this install has no private glossary location to write to"
        )
    existing = load_domain_glossary()
    if any(_compile_term(known).fullmatch(english) for known in existing):
        return {"english": english, "korean": korean, "added": False,
                "reason": "already_present"}
    if any(_compile_term(known_korean).fullmatch(korean)
           for known_korean in existing.values()):
        raise LiveTermError("the Korean source already has a different English glossary target")
    local = load_local_domain_glossary()
    if len(local) + len(load_local_ko_only_glossary()) >= LIVE_DOMAIN_ENTRY_MAX_ENTRIES:
        raise LiveTermError(
            f"the local domain glossary is full ({LIVE_DOMAIN_ENTRY_MAX_ENTRIES} entries)"
        )
    local[english] = korean
    _atomic_write_json(local_domain_glossary_path(), local)
    return {"english": english, "korean": korean, "added": True, "reason": "added"}


def add_local_ko_only_glossary_entry(english_raw: Any, korean_raw: Any) -> dict[str, Any]:
    """Serialize a Korean-recognition pair with legacy local pair mutations."""
    with _LOCAL_DOMAIN_WRITE_LOCK:
        return _add_local_ko_only_glossary_entry(english_raw, korean_raw)


def _add_local_ko_only_glossary_entry(english_raw: Any, korean_raw: Any) -> dict[str, Any]:
    """Atomically add one Korean source and English target without an EN edge."""
    if not isinstance(english_raw, str) or not isinstance(korean_raw, str):
        raise LiveTermError("a domain glossary entry needs both an English and a Korean side")
    english = validate_live_term(english_raw)
    korean = validate_live_term(korean_raw)
    if _HANGUL_RE.search(english) or not _HANGUL_RE.search(korean):
        raise LiveTermError("a Korean-recognition pair needs an English target and Korean source")
    if os.environ.get("MALBIT_PRODUCTION") == "1" and os.path.realpath(
        _override_glossary_dir()
    ) == os.path.realpath(_base_glossary_dir()):
        raise LiveTermError("this install has no private glossary location to write to")
    local = load_local_ko_only_glossary(for_write=True)
    existing = load_domain_glossary()
    ko_only = load_source_side_ko_only()
    for known, known_korean in existing.items():
        if _compile_term(known).fullmatch(english):
            if known.casefold() in ko_only and known_korean == korean:
                return {"english": english, "korean": korean, "added": False,
                        "reason": "already_present"}
            raise LiveTermError("the English key conflicts with an existing glossary pair or direction")
        if _compile_term(known_korean).fullmatch(korean):
            raise LiveTermError("the Korean source already has a different English glossary target")
    if len(local) + len(load_local_domain_glossary()) >= LIVE_DOMAIN_ENTRY_MAX_ENTRIES:
        raise LiveTermError(
            f"the local domain glossary is full ({LIVE_DOMAIN_ENTRY_MAX_ENTRIES} entries)"
        )
    local[english] = korean
    _atomic_write_json(local_ko_only_glossary_path(), local)
    return {"english": english, "korean": korean, "added": True, "reason": "added"}


def load_source_side_ko_only() -> frozenset[str]:
    """English glossary keys that must NOT match in English source text.

    See glossary/source_side_ko_only.json for the full rationale. Two classes:
    homographs whose everyday English meaning differs from the domain one
    ("die"), and Korean shop-floor slang the product should RECOGNIZE in
    ko-en but never PRODUCE in en-ko ("빠꾸", "단도리", ...). Both were
    shipping before 2026-08-06 and both corrupted en-ko output.

    Missing or malformed base file -> empty base set, i.e. exactly the pre-fix
    behavior. Failing closed here would silently disable the whole glossary
    over a policy file, which is a worse trade than the bug it guards. Local
    recognition pairs contribute their own keys from the same atomic source
    that supplies their Korean values.
    """
    payload = _load_base_json("source_side_ko_only.json", dict, {})
    keys = payload.get("english_keys")
    base_keys = keys if isinstance(keys, list) else []
    return frozenset(k.casefold() for k in (*base_keys, *load_local_ko_only_glossary())
                     if isinstance(k, str) and k)


def _protected_terms_with_user_vocab(
    protected_terms: list[str], user_vocabulary: dict
) -> list[str]:
    """Fold user_vocabulary's canonical surfaces into the protected-term list.

    2026-08-03: user_vocabulary was ASR-prompt-biasing only -- adding a
    proper noun there (e.g. a company name) never protected it from
    mistranslation, so a term correctly transcribed could still be mangled by
    the MT model. Only the `term` field is used (never the `ko` rendering):
    protecting a Korean-only surface verbatim would leak untranslated Hangul
    into an otherwise-English translation instead of being translated -- the
    wrong fix for that direction (a domain_glossary EN<->KO pair is the
    correct tool there).

    Applied ONLY at load time (`_publish_snapshot`, sourced from the actual
    files), never inside `sorted_protected_terms()` or `_replace_snapshot()`:
    tests (and any other caller) that set `engine.protected_terms = [...]`
    directly expect EXACTLY that list, not real on-disk vocabulary silently
    reappearing underneath their override.

    Only genuinely-new surfaces are appended; the input list is otherwise
    preserved exactly as-is (including a pre-existing duplicate such as
    protected_terms.json's repeated "FMEA" entry) -- the manifest's pinned
    `expected_count` counts raw file entries, duplicates included, and this
    helper must not silently change that count by deduplicating the whole
    list (`sorted_protected_terms()` already dedups at match time).
    """
    merged = list(protected_terms or ())
    seen = set(merged)
    for e in (user_vocabulary or {}).get("terms", []) or []:
        if not isinstance(e, dict):
            continue
        surface = str(e.get("term", "")).strip()
        if surface and surface not in seen:
            merged.append(surface)
            seen.add(surface)
    return merged


def _merge_local_glossary_override(data: dict, filename: str, list_key: str) -> dict:
    """Merge an optional, gitignored, machine-local override on top of the
    tracked base file (2026-07-27: no employer/company name should be
    committed to a shared or public repo, but a real deployment still needs
    its own proper-noun corrections to stay accurate). `filename` lives under
    Application Support/Malbit/glossary (or the platform equivalent), never in
    the signed base bundle. A missing or malformed override degrades silently
    to the tracked base only -- this is optional upkeep, never a requirement
    to run the app."""
    production = os.environ.get("MALBIT_PRODUCTION") == "1"
    override_dir = _override_glossary_dir()
    managed = load_managed_glossary(
        __import__("pathlib").Path(override_dir), production=production
    )
    if managed is not None:
        managed_key = (
            "user_dictionary" if list_key == "corrections" else "user_vocabulary"
        )
        override = managed[managed_key]
        extra = override.get(list_key)
        merged = dict(data)
        merged[list_key] = list(data.get(list_key, [])) + list(extra)
        if list_key == "terms" and "max_prompt_terms" in override:
            merged["max_prompt_terms"] = override["max_prompt_terms"]
        return merged
    # Unsigned personal files are a contributor convenience only. They can
    # never participate in authoritative production normalization/translation.
    if production:
        return data
    path = os.path.join(override_dir, filename)
    try:
        with open(path, "r", encoding="utf-8") as f:
            refuse_isolated_owner_glossary(f)
            override = json.load(f)
    except (FileNotFoundError, OSError, ValueError):
        return data
    if not isinstance(override, dict):
        return data
    extra = override.get(list_key)
    if not isinstance(extra, list):
        return data
    merged = dict(data)
    merged[list_key] = list(data.get(list_key, [])) + extra
    return merged


def _rewrite_rule_signature(rule: dict[str, Any]) -> str:
    """Return a stable identity for the semantic contents of a rewrite rule."""
    canonical = {
        "from": str(rule.get("from", "")).strip(),
        "to": str(rule.get("to", "")).strip(),
        "lang": str(rule.get("lang", "any")).strip().lower() or "any",
        "case_sensitive": bool(rule.get("case_sensitive", False)),
        "space_insensitive": bool(rule.get("space_insensitive", False)),
        "regex": bool(rule.get("regex", False)),
    }
    body = json.dumps(
        canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def _load_user_dictionary_with_provenance() -> tuple[dict, dict[str, tuple[str, ...]]]:
    """Load rewrite candidates and retain their trust provenance out of band.

    The public dictionary shape stays backward compatible. Provenance is keyed
    by a deterministic rule signature so it cannot be forged by an extra field
    in a candidate row.
    """
    data = _load_base_json("user_dictionary.json", dict, {})
    provenance = {
        _rewrite_rule_signature(rule): ("user_dictionary",)
        for rule in data.get("corrections", [])
        if isinstance(rule, dict)
    }
    production = os.environ.get("MALBIT_PRODUCTION") == "1"
    override_dir = _override_glossary_dir()
    managed = load_managed_glossary(
        __import__("pathlib").Path(override_dir), production=production
    )
    merged = dict(data)
    merged["corrections"] = list(data.get("corrections", []))
    if managed is not None:
        extra = managed["user_dictionary"]["corrections"]
        merged["corrections"].extend(extra)
        for rule in extra:
            signature = _rewrite_rule_signature(rule)
            existing = provenance.get(signature, ())
            provenance[signature] = tuple(
                _dedup(
                    list(existing)
                    + ["user_dictionary", "authenticated_managed_dictionary"]
                )
            )
    # D-8: validated, user-confirmed rules are eligible in production. The
    # historical hand-editable file remains development-only.
    local_rules = load_local_dictionary_corrections()
    if not production:
        local_rules += _load_legacy_local_dictionary_corrections()
    known = {_rewrite_rule_signature(rule) for rule in merged["corrections"]
             if isinstance(rule, dict)}
    for rule in local_rules:
        if isinstance(rule, dict):
            signature = _rewrite_rule_signature(rule)
            if signature not in known:
                merged["corrections"].append(rule)
                known.add(signature)
            provenance[signature] = (
                "user_dictionary",
                "user_confirmed_local_rewrite" if rule.get("source") == "user-confirmed"
                else "legacy_local_dictionary_override",
            )
    return merged, provenance


def load_user_dictionary() -> dict:
    data, _provenance = _load_user_dictionary_with_provenance()
    return data


# User-vocabulary prompt injection (TRAINING_PLAN M5). Prior measurement: big
# term lists in a Whisper initial_prompt act as autoregressive ATTRACTORS and
# hurt accuracy, so injection is capped small. The file may lower the cap via
# "max_prompt_terms"; it can never raise it past the hard ceiling.
USER_VOCAB_PROMPT_CAP_DEFAULT = 8
USER_VOCAB_PROMPT_CAP_MAX = 10

# 2026-08-07: the hard ceiling on a BASE domain Whisper initial_prompt, in
# whitespace-separated tokens. The English prompt already had this bound as a
# test assertion (test_whisper_prompt_is_prose_not_token_list, "< 30"); naming
# it here makes it the same enforced budget for the Korean prompt, which grew
# when the review's price/logistics terms were added. The number is not
# arbitrary: a prompt long enough to read as a LIST is what produced the
# measured PPM/PPAP repetition loops, and 30 tokens of ordinary prose is
# comfortably short of that while leaving room for a second sentence.
#
# Scope: the two base prompts (get_whisper_prompt without user vocabulary,
# get_korean_whisper_prompt). The optional user-vocabulary sentence is capped
# separately and by COUNT of terms (USER_VOCAB_PROMPT_CAP_*), which is the
# lever that already governs it.
PROMPT_TOKEN_CAP = 30

_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
_HANGUL_RE = re.compile(r"[가-힣ᄀ-ᇿ㄰-㆏]")

# 2026-08-03: Korean particle (josa) repair after a Latin-script protected
# term is restored. A restored term (e.g. "DemoSupplier") is a placeholder swap at
# generation time -- the model saw only an opaque tag and had to GUESS the
# correct consonant/vowel-ending particle form, which is a coin flip. This
# table follows the standard convention for attaching josa to Latin-script/
# numeric tokens in Korean text: look at how a Korean speaker reads the
# term's LAST character ALOUD (the letter or digit's Korean name) and use
# THAT syllable's batchim (final-consonant) status. Only the three pairs the
# audit named as the actual coin flip are covered (이/가, 을/를, 은/는) --
# 과/와, 으로/로 etc. are rarer in this register and add ambiguity (으로/로
# also depends on whether the batchim is specifically ㄹ) for little gain.
_LAST_LETTER_HAS_BATCHIM = {
    # Only letters whose Korean name ends in a batchim-bearing syllable:
    # L->엘(ㄹ), M->엠(ㅁ), N->엔(ㄴ), R->알(ㄹ). Every other letter's Korean
    # name ends in a bare vowel sound (에이, 비, 씨, 디, 이, 에프, 지, 아이,
    # 제이, 케이, 오, 피, 큐, 에스, 티, 유, 브이, 더블유, 엑스, 와이, 지/제트).
    "L": True, "M": True, "N": True, "R": True,
}
_LAST_DIGIT_HAS_BATCHIM = {
    # 0=영/공(ㅇ), 1=일(ㄹ), 3=삼(ㅁ), 6=육(ㄱ), 7=칠(ㄹ), 8=팔(ㄹ) all end in
    # a batchim; 2=이, 4=사, 5=오, 9=구 end in a bare vowel.
    "0": True, "1": True, "3": True, "6": True, "7": True, "8": True,
    "2": False, "4": False, "5": False, "9": False,
}
# Letters/digits whose Korean name ends in ㄹ (엘, 알, 일, 칠, 팔): they take 로,
# not 으로, like a Hangul syllable ending in ㄹ.
_LAST_LETTER_RIEUL = frozenset("LR")
_LAST_DIGIT_RIEUL = frozenset("178")

# (after a final consonant, after a vowel). Longest alternatives first so a
# multi-syllable particle is never read as its one-syllable prefix.
_JOSA_PAIRS = (
    ("이에요", "예요"), ("이라고", "라고"), ("이랑", "랑"), ("이나", "나"),
    ("이", "가"), ("을", "를"), ("은", "는"), ("과", "와"),
)
_JOSA_RO = ("으로", "로")
_JOSA_ALTERNATION = "|".join(
    sorted((p for pair in (*_JOSA_PAIRS, _JOSA_RO) for p in pair), key=lambda p: -len(p))
)
# What may follow a particle for it to still be that particle rather than the
# first syllable of another word: nothing Hangul, or a bare 요 (는요, 가요).
# 이에요/예요 end the word; (으)로 may take a postposition; 이라고/라고 take a verb.
_JOSA_TAIL = (
    r"(?:(?![가-힣])|(?=요(?![가-힣]))"
    r"|(?<=[로])(?=(?:부터|서|써|는|도|만|의)(?![가-힣]))"
    r"|(?<=라고)(?=[가-힣]))"
)
_JOSA_RE_CACHE: dict[str, "re.Pattern"] = {}


def _term_final_kind(term: str) -> str | None:
    """How a Korean speaker ends the term aloud: "vowel", "batchim" or "rieul"
    (final ㄹ, which behaves like a vowel for (으)로). None when the last
    character is neither Hangul, a Latin letter nor a digit."""
    if not term:
        return None
    last = term[-1]
    if "가" <= last <= "힣":
        final = (ord(last) - ord("가")) % 28
        return "vowel" if final == 0 else ("rieul" if final == 8 else "batchim")
    if last.isascii() and last.isalpha():
        if last.upper() in _LAST_LETTER_RIEUL:
            return "rieul"
        return "batchim" if _LAST_LETTER_HAS_BATCHIM.get(last.upper(), False) else "vowel"
    if last.isdigit():
        if last in _LAST_DIGIT_RIEUL:
            return "rieul"
        return "batchim" if _LAST_DIGIT_HAS_BATCHIM.get(last, False) else "vowel"
    return None


def _term_final_has_batchim(term: str) -> bool | None:
    """None means "not a Latin letter/digit ending -- nothing to repair"
    (e.g. a term ending in Hangul, which needs no josa help)."""
    if not term:
        return None
    last = term[-1]
    if last.isascii() and last.isalpha():
        return _LAST_LETTER_HAS_BATCHIM.get(last.upper(), False)
    if last.isdigit():
        return _LAST_DIGIT_HAS_BATCHIM.get(last, False)
    return None


def _repair_josa(text: str, terms) -> str:
    """Fix the Korean particle immediately after each of `terms` (Latin-
    script protected terms actually restored into THIS text) when the model
    chose the wrong batchim form. A no-op for any term whose last character
    isn't a Latin letter/digit, and for text where the particle already
    matches -- this only ever corrects a wrong guess, never touches
    anything else. Requires the particle NOT be followed by more Hangul
    beyond what _JOSA_TAIL allows (a bare 요, or the postposition of a
    (으)로): any other Hangul directly after means the matched character is
    the start of an unrelated word, not a particle."""
    result = text
    seen: set[str] = set()
    for term in terms:
        if term in seen or not term:
            continue
        seen.add(term)
        if _term_final_has_batchim(term) is None:
            continue
        result = _repair_josa_after(result, term, _term_final_kind(term))
    return result


def _repair_josa_after(text: str, surface: str, kind: str | None) -> str:
    """Rewrite the particle directly attached to `surface` so it agrees with
    how the term ends aloud (`kind`: "vowel" / "batchim" / "rieul")."""
    if kind is None:
        return text
    pattern = _JOSA_RE_CACHE.get(surface)
    if pattern is None:
        pattern = re.compile(re.escape(surface) + f"({_JOSA_ALTERNATION}){_JOSA_TAIL}")
        _JOSA_RE_CACHE[surface] = pattern

    def fix(match):
        particle = match.group(1)
        if particle in _JOSA_RO:
            return surface + (_JOSA_RO[0] if kind == "batchim" else _JOSA_RO[1])
        for pair in _JOSA_PAIRS:
            if particle in pair:
                return surface + pair[0 if kind in ("batchim", "rieul") else 1]
        return match.group(0)

    return pattern.sub(fix, text)


# Inside restored text, a sentence opens after . ! ? (plus any closing quote or
# bracket) and whitespace; an opening quote may precede the term. The very start
# of the output is left to _capitalize_first, which already owns it.
_SENTENCE_START_RE = re.compile(r"""[.!?]["')\]”’]*\s+["'“‘(\[]*$""")
_ABBREVIATION_END_RE = re.compile(
    r"(?:^|[^A-Za-z])(?:e\.g|i\.e|etc|vs|approx|no|fig|max|min|ref|dia|inc|ltd|rev|est|vol|cf)\.$",
    re.IGNORECASE,
)


def _starts_sentence(text: str, pos: int) -> bool:
    prefix = text[:pos]
    match = _SENTENCE_START_RE.search(prefix)
    if match is None:
        return False
    return not (prefix[match.start()] == "."
                and _ABBREVIATION_END_RE.search(prefix[:match.start() + 1]))


def _capitalizable_term(term: str) -> bool:
    """A glossary target whose first letter may be raised at a sentence start.
    An approved form with an upper-case letter or a digit is case-sensitive."""
    return (bool(term) and term[0].isascii() and term[0].islower()
            and not any(c.isupper() or c.isdigit() for c in term))


def load_user_vocabulary() -> dict:
    """Load glossary/user_vocabulary.json (user-editable custom vocabulary).

    Unlike the curated glossary files this one is meant to be hand-edited by
    end users (and later a UI), so a malformed file degrades to empty instead
    of crashing the sidecar.
    """
    path = os.path.join(_base_glossary_dir(), "user_vocabulary.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            refuse_isolated_owner_glossary(f)
            data = json.load(f)
            data = data if isinstance(data, dict) else {}
    except OSError as error:
        if os.environ.get("MALBIT_PRODUCTION") == "1":
            raise RuntimeError(f"required base glossary is unavailable: {path}") from error
        data = {}
    except ValueError as e:  # malformed user-edited JSON must not kill the app
        if os.environ.get("MALBIT_PRODUCTION") == "1":
            raise RuntimeError(f"required base glossary is invalid: {path}: {e}") from e
        print(f"[terminology] user_vocabulary.json ignored (invalid JSON): {e}")
        data = {}
    return _merge_local_glossary_override(data, "user_vocabulary.local.json", "terms")


_ASCII_PLACEHOLDER_RE = re.compile(r"\[\[\s*([PG])\s*(\d+)\s*\]\]", re.IGNORECASE)
_LEGACY_PLACEHOLDER_RE = re.compile(
    r"[⟨<(\[]\s*((?:PROT|GLOSS)\s*_\s*\d+)\s*[⟩>)\]]",
    re.IGNORECASE,
)
_BARE_PLACEHOLDER_RE = re.compile(r"\b(?:PROT|GLOSS)\s*_\s*\d+\b", re.IGNORECASE)


def contains_placeholder_residue(text: str) -> bool:
    return bool(
        _ASCII_PLACEHOLDER_RE.search(text or "")
        or _LEGACY_PLACEHOLDER_RE.search(text or "")
        or _BARE_PLACEHOLDER_RE.search(text or "")
    )


def scrub_placeholder_residue(text: str) -> str:
    """Remove any raw placeholder residue that survived restore().

    This is the last guard before text reaches the UI. Normal restore should
    replace active tags; this scrub catches unknown/mangled tags from model
    output without weakening the protect->translate->restore contract.
    """
    result = _ASCII_PLACEHOLDER_RE.sub("", text or "")
    result = _LEGACY_PLACEHOLDER_RE.sub("", result)
    result = _BARE_PLACEHOLDER_RE.sub("", result)
    return " ".join(result.split())


def _placeholder_variants(tag: str) -> list[str]:
    m = re.fullmatch(r"\[\[([PG])(\d+)\]\]", tag)
    if not m:
        return [tag]
    kind, idx = m.group(1), m.group(2)
    legacy = "PROT" if kind == "P" else "GLOSS"
    return [
        tag,
        f"[[ {kind}{idx} ]]",
        f"[[{kind}_{idx}]]",
        f"<{legacy}_{idx}>",
        f"({legacy}_{idx})",
        f"[{legacy}_{idx}]",
        f"⟨{legacy}_{idx}⟩",
    ]


def _load_captured_terminology() -> tuple[
    list[str], dict[str, str], dict[str, Any], dict[str, Any],
    dict[str, tuple[str, ...]], frozenset[str],
    effective_glossary.CapturedGlossaryBundle, dict[str, Any] | None,
]:
    """Parse every runtime terminology input from one descriptor capture."""
    production = os.environ.get("MALBIT_PRODUCTION") == "1"
    bundle = effective_glossary.capture_source_bundle(
        Path(_base_glossary_dir()),
        Path(_override_glossary_dir()),
        managed_policy_path=enterprise_policy.policy_path(),
        allow_missing_required=not production,
    )
    base_roles = {
        "protected_terms.json": "base_protected_terms",
        "domain_glossary.json": "base_domain_glossary",
        "user_dictionary.json": "base_user_dictionary",
        "user_vocabulary.json": "base_user_vocabulary",
        "source_side_ko_only.json": "base_source_side_policy",
    }
    if production:
        manifest = bundle.source("base_manifest")
        assert manifest is not None
        verified = verify_glossary_bytes(
            manifest,
            {name: bundle.source(role) for name, role in base_roles.items()},
        )
        if not verified["valid"]:
            reasons = ", ".join(verified["invalid_reasons"]) or "unknown"
            raise RuntimeError(
                f"required base glossary failed integrity verification: {reasons}"
            )

    protected_base = _captured_json(
        bundle, "base_protected_terms", list, [], optional=not production
    )
    local_protected = _captured_json(
        bundle, "local_protected_terms", list, [], optional=True
    )
    protected_terms = list(protected_base) + [
        unicodedata.normalize("NFC", term).strip()
        for term in local_protected
        if isinstance(term, str) and term.strip()
    ]

    domain_glossary = dict(_captured_json(
        bundle, "base_domain_glossary", dict, {}, optional=not production
    ))
    local_domain = _captured_json(
        bundle, "local_domain_glossary", dict, {}, optional=True
    )
    for key, value in local_domain.items():
        if isinstance(key, str) and isinstance(value, str):
            normalized_key = unicodedata.normalize("NFC", key).strip()
            normalized_value = unicodedata.normalize("NFC", value).strip()
            if normalized_key and normalized_value:
                domain_glossary[normalized_key] = normalized_value

    source_policy = _captured_json(
        bundle, "base_source_side_policy", dict, {}, optional=not production
    )
    policy_keys = source_policy.get("english_keys")
    source_side_ko_only = frozenset(
        key.casefold() for key in policy_keys
        if isinstance(key, str) and key
    ) if isinstance(policy_keys, list) else frozenset()
    local_ko_only = _normalized_ko_only_pairs(_captured_json(
        bundle, "local_source_side_glossary", dict, {}, optional=True
    ))
    domain_glossary.update(local_ko_only)
    source_side_ko_only = source_side_ko_only | frozenset(
        key.casefold() for key in local_ko_only
    )

    user_dictionary = dict(_captured_json(
        bundle, "base_user_dictionary", dict, {}, optional=not production
    ))
    user_vocabulary = dict(_captured_json(
        bundle, "base_user_vocabulary", dict, {}, optional=not production
    ))
    managed = _captured_managed_glossary(bundle)
    if managed is not None:
        user_dictionary["corrections"] = list(
            user_dictionary.get("corrections", [])
        ) + list(managed["user_dictionary"]["corrections"])
        managed_vocabulary = managed["user_vocabulary"]
        user_vocabulary["terms"] = list(user_vocabulary.get("terms", [])) + list(
            managed_vocabulary["terms"]
        )
        if "max_prompt_terms" in managed_vocabulary:
            user_vocabulary["max_prompt_terms"] = managed_vocabulary["max_prompt_terms"]
    elif not production:
        local_vocabulary = _captured_json(
            bundle, "local_user_vocabulary", dict, {}, optional=True
        )
        extra_terms = local_vocabulary.get("terms")
        if isinstance(extra_terms, list):
            user_vocabulary["terms"] = list(user_vocabulary.get("terms", [])) + extra_terms

    provenance = {
        _rewrite_rule_signature(rule): ("user_dictionary",)
        for rule in user_dictionary.get("corrections", [])
        if isinstance(rule, dict)
    }
    if managed is not None:
        for rule in managed["user_dictionary"]["corrections"]:
            signature = _rewrite_rule_signature(rule)
            provenance[signature] = tuple(_dedup(
                list(provenance.get(signature, ()))
                + ["user_dictionary", "authenticated_managed_dictionary"]
            ))

    confirmed_payload = _captured_json(
        bundle, "local_confirmed_rewrites", (dict, list), [], optional=True
    )
    local_rules = [
        _active_local_rule(row)
        for row in _validated_local_dictionary_corrections(confirmed_payload, include_disabled=False)
    ]
    if not production:
        legacy = _captured_json(
            bundle, "local_legacy_dictionary", (dict, list), [], optional=True
        )
        rows = legacy.get("corrections") if isinstance(legacy, dict) else legacy
        if isinstance(rows, list):
            local_rules.extend(row for row in rows if isinstance(row, dict))
    merged_rules = list(user_dictionary.get("corrections", []))
    known = {
        _rewrite_rule_signature(rule) for rule in merged_rules if isinstance(rule, dict)
    }
    for rule in local_rules:
        signature = _rewrite_rule_signature(rule)
        if signature not in known:
            merged_rules.append(rule)
            known.add(signature)
        provenance[signature] = (
            "user_dictionary",
            "user_confirmed_local_rewrite" if rule.get("source") == "user-confirmed"
            else "legacy_local_dictionary_override",
        )
    user_dictionary["corrections"] = merged_rules
    protected_terms = _protected_terms_with_user_vocab(
        protected_terms, user_vocabulary
    )
    authority = None if managed is None else {
        key: managed[key] for key in ("authority_id", "key_id", "revision")
    }
    return (
        protected_terms, domain_glossary, user_dictionary, user_vocabulary,
        provenance, source_side_ko_only, bundle, authority,
    )


@dataclass(frozen=True)
class GlossarySnapshot:
    """One immutable, self-consistent view of every terminology source.

    S0.002: `reload()` (triggered by a glossary edit while meetings are live)
    used to rebind `protected_terms`/`glossary`/`user_dictionary` on the engine
    as three separate attribute writes. A request that read one attribute
    before the reload and another after it was assembled from two DIFFERENT
    glossary versions -- for a safety layer whose whole job is that protected
    terms survive translation intact, "which glossary did this request
    actually use" has to have exactly one answer.

    The engine now publishes an immutable snapshot as a SINGLE attribute
    write, and every request captures the snapshot object once. A reload
    swaps the pointer; in-flight requests keep the version they started with
    and finish under it, and `digest` records which one that was.
    """

    protected_terms: tuple[str, ...]
    glossary: tuple[tuple[str, str], ...]
    user_dictionary: Mapping[str, Any]
    user_vocabulary: Mapping[str, Any]
    rewrite_rule_provenance: Mapping[str, tuple[str, ...]]
    digest: str
    source_side_ko_only: frozenset[str] = frozenset()
    effective_glossary_evidence_bytes: bytes | None = None
    engine_instance_id: str = ""
    load_event_id: str = ""
    reload_sequence: int = 0

    @staticmethod
    def build(
        protected_terms, glossary, user_dictionary, user_vocabulary,
        rewrite_rule_provenance,
        source_side_ko_only=(),
        *,
        effective_glossary_evidence=None,
        engine_instance_id="",
        load_event_id="",
        reload_sequence=0,
    ) -> "GlossarySnapshot":
        terms = tuple(protected_terms or ())
        entries = tuple(sorted((glossary or {}).items()))
        # Identifies the exact terminology content a translation ran under, so
        # a disputed line can be traced to a glossary version after the fact.
        h = hashlib.sha256()
        for t in terms:
            h.update(b"P\x00")
            h.update(t.encode("utf-8"))
            h.update(b"\x00")
        for en, ko in entries:
            # A managed-glossary value can be a structured dict rather than a
            # plain string, so serialize generically instead of assuming str.
            h.update(b"G\x00")
            h.update(str(en).encode("utf-8"))
            h.update(b"\x00")
            h.update(json.dumps(ko, sort_keys=True, ensure_ascii=False,
                                default=str).encode("utf-8"))
            h.update(b"\x00")
        h.update(b"U\x00")
        # dict() first: a re-published snapshot hands back the previous
        # MappingProxyType, which json cannot serialize directly.
        dictionary_value = _thaw(user_dictionary or {})
        vocabulary_value = _thaw(user_vocabulary or {})
        provenance_value = _thaw(rewrite_rule_provenance or {})
        h.update(json.dumps(dictionary_value, sort_keys=True,
                            ensure_ascii=False, default=str).encode("utf-8"))
        # 2026-08-03: user_vocabulary terms are now also matched during
        # protect/restore (sorted_protected_terms() below), so the digest must
        # cover them too -- otherwise "which glossary did this request
        # actually use" (S0.002) would silently omit an input that now
        # changes translation output.
        h.update(b"V\x00")
        h.update(json.dumps(vocabulary_value, sort_keys=True,
                            ensure_ascii=False, default=str).encode("utf-8"))
        policy = frozenset(str(value).casefold() for value in source_side_ko_only)
        h.update(b"S\x00")
        h.update(json.dumps(sorted(policy), ensure_ascii=False,
                            separators=(",", ":")).encode("utf-8"))
        return GlossarySnapshot(
            protected_terms=terms,
            glossary=entries,
            user_dictionary=_freeze(dictionary_value),
            user_vocabulary=_freeze(vocabulary_value),
            rewrite_rule_provenance=_freeze(provenance_value),
            digest=h.hexdigest(),
            source_side_ko_only=policy,
            effective_glossary_evidence_bytes=(
                effective_glossary.canonical_json_bytes(effective_glossary_evidence)
                if effective_glossary_evidence is not None else None
            ),
            engine_instance_id=engine_instance_id,
            load_event_id=load_event_id,
            reload_sequence=reload_sequence,
        )

    @cached_property
    def phonetic_index(self):
        from phonetic_shortlist import PhoneticShortlist
        # User-approved pronunciation variants stay bound to this immutable
        # snapshot; a reload never mixes candidates from another glossary.
        aliases = {}
        for rule in self.user_dictionary.get("corrections", ()):
            if isinstance(rule, Mapping) and rule.get("to") and rule.get("from"):
                aliases.setdefault(rule["to"], []).append(rule["from"])
        return PhoneticShortlist(dict(self.glossary), aliases=aliases)

    @cached_property
    def compiled_matching(self):
        protected = tuple(self.sorted_protected_terms())
        glossary = tuple(self.sorted_glossary())
        terms = protected + tuple(term for pair in glossary for term in pair)
        return protected, glossary, compile_glossary(self.digest, "all", terms)

    def sorted_protected_terms(self) -> list[str]:
        # Longest-first so "PFMEA" is tagged before "FMEA" and nested/partial
        # terms never break an already-inserted placeholder. Dedup handles the
        # duplicate "FMEA" entry in protected_terms.json.
        return sorted(_dedup(t for t in self.protected_terms if t),
                      key=len, reverse=True)

    def sorted_glossary(self) -> list[tuple[str, str]]:
        # Longest-first across both languages to avoid nested-phrase breakage.
        return sorted(self.glossary,
                      key=lambda kv: max(len(kv[0]), len(kv[1])), reverse=True)


_EMPTY_SNAPSHOT = GlossarySnapshot.build((), {}, {}, {}, {})

# Compatibility/debug view retained for callers that inspect the source-side
# policy. Runtime requests use the policy captured in ``GlossarySnapshot`` so
# glossary reloads remain internally consistent.
_SOURCE_SIDE_KO_ONLY = load_source_side_ko_only()

@dataclass(frozen=True)
class TerminologyRequest:
    """Immutable placeholder state for exactly one protect/restore operation.

    Translation requests may run concurrently in opposite directions. Keeping
    these maps on ``TerminologyEngine`` allowed one request's ``protect()`` to
    overwrite another request before ``restore()``. The explicit context is the
    authoritative API; ``protect()``/``restore()`` retain compatibility through
    a task/thread-local ContextVar.

    ``snapshot`` pins the exact terminology version this request was built
    from, so a concurrent ``reload()`` cannot change the rules underneath a
    translation that is already in flight (S0.002).
    """

    protected_text: str
    protected_map: Mapping[str, str]
    glossary_map: Mapping[str, tuple[str, str]]
    snapshot: GlossarySnapshot = _EMPTY_SNAPSHOT


_EMPTY_REQUEST = TerminologyRequest(
    protected_text="",
    protected_map=MappingProxyType({}),
    glossary_map=MappingProxyType({}),
    snapshot=_EMPTY_SNAPSHOT,
)


class TerminologyEngine:
    # Class-level default so an engine built without __init__ (tests that use
    # object.__new__ to skip glossary verification) can still read and assign
    # the terminology properties before any snapshot has been published.
    _snapshot: "GlossarySnapshot" = _EMPTY_SNAPSHOT

    def __init__(self):
        self._engine_instance_id = str(uuid.uuid4())
        self._snapshot_lock = threading.RLock()
        # This is the first authoritative glossary consumer created by the
        # sidecar, so production startup cannot reach the listening/ready state
        # with a partial, stale, or modified Windows/macOS resource bundle.
        self._publish_snapshot()
        # Each engine owns a distinct ContextVar. This preserves the historical
        # protect(text) -> restore(output) API without process-global or
        # engine-global mutable request maps.
        self._active_request: ContextVar[TerminologyRequest] = ContextVar(
            f"malbit_terminology_request_{id(self)}", default=_EMPTY_REQUEST
        )

    @property
    def _protected_map(self) -> Mapping[str, str]:
        """Compatibility view of the current task/thread's protected terms."""
        return self._active_request.get().protected_map

    @property
    def _glossary_map(self) -> Mapping[str, tuple[str, str]]:
        """Compatibility view of the current task/thread's glossary terms."""
        return self._active_request.get().glossary_map

    def reload(self):
        self._publish_snapshot()

    def _mutation_lock(self) -> threading.RLock:
        lock = getattr(self, "_snapshot_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._snapshot_lock = lock
        return lock

    def _instance_id(self) -> str:
        identity = getattr(self, "_engine_instance_id", "")
        if not identity:
            identity = str(uuid.uuid4())
            self._engine_instance_id = identity
        return identity

    def _publish_snapshot(self):
        """Load every terminology source and publish it as ONE atomic write.

        S0.002: the individual `protected_terms`/`glossary`/`user_dictionary`
        attributes remain as read-only compatibility views onto the current
        snapshot, so existing callers are unchanged, but nothing can observe a
        half-applied reload -- readers either see the whole old version or the
        whole new one, never a mix.
        """
        with self._mutation_lock():
            (
                protected_terms,
                domain_glossary,
                user_dictionary,
                user_vocabulary,
                rewrite_rule_provenance,
                source_side_ko_only,
                bundle,
                managed_authority,
            ) = _load_captured_terminology()
            try:
                evidence = effective_glossary.build_directional_load_evidence(
                    protected_terms,
                    domain_glossary,
                    source_side_ko_only,
                    bundle.inventory,
                    managed_authority=managed_authority,
                )
            except effective_glossary.EffectiveGlossaryError:
                # Runtime semantics remain available, but an unrepresentable or
                # incomplete development/local load must never mint an attestation.
                # Production's signed complete base still fails above before here.
                evidence = None
            previous_sequence = getattr(self._snapshot, "reload_sequence", 0)
            self._snapshot = GlossarySnapshot.build(
                protected_terms,
                domain_glossary,
                user_dictionary,
                user_vocabulary,
                rewrite_rule_provenance,
                source_side_ko_only,
                effective_glossary_evidence=evidence,
                engine_instance_id=self._instance_id(),
                load_event_id=str(uuid.uuid4()),
                reload_sequence=previous_sequence + 1,
            )

    def build_effective_glossary_attestation(
        self,
        *,
        session_id: str,
        build_identity: str,
        config_identity: str,
    ) -> dict[str, object]:
        """Return content-free identity for the exact current captured load."""
        snapshot = self._snapshot
        evidence_bytes = snapshot.effective_glossary_evidence_bytes
        if evidence_bytes is None:
            raise RuntimeError(
                "effective glossary attestation is unavailable after an in-memory override"
            )
        evidence = json.loads(evidence_bytes)
        return effective_glossary.build_runtime_attestation(
            evidence,
            engine_instance_id=snapshot.engine_instance_id,
            load_event_id=snapshot.load_event_id,
            reload_sequence=snapshot.reload_sequence,
            session_id=session_id,
            build_identity=build_identity,
            config_identity=config_identity,
        )

    @property
    def snapshot(self) -> GlossarySnapshot:
        """The terminology version a request started right now would use."""
        return self._snapshot

    def _replace_snapshot(self, **changes):
        """Rebuild and publish a whole snapshot from a single-field change.

        Assigning `engine.glossary = {...}` (tests, and the managed-glossary
        paths) stays supported, but it now republishes a COMPLETE snapshot in
        one attribute write rather than mutating a field other readers may be
        halfway through -- the S0.002 invariant holds for every writer, not
        just `reload()`.
        """
        with self._mutation_lock():
            current = self._snapshot
            self._snapshot = GlossarySnapshot.build(
                changes.get("protected_terms", current.protected_terms),
                changes.get("glossary", dict(current.glossary)),
                changes.get("user_dictionary", current.user_dictionary),
                changes.get("user_vocabulary", current.user_vocabulary),
                changes.get("rewrite_rule_provenance",
                            current.rewrite_rule_provenance),
                current.source_side_ko_only,
                engine_instance_id=self._instance_id(),
                load_event_id=str(uuid.uuid4()),
                reload_sequence=current.reload_sequence + 1,
            )

    @property
    def protected_terms(self) -> list[str]:
        return list(self._snapshot.protected_terms)

    @protected_terms.setter
    def protected_terms(self, value):
        self._replace_snapshot(protected_terms=value)

    @property
    def glossary(self) -> dict[str, str]:
        return dict(self._snapshot.glossary)

    @glossary.setter
    def glossary(self, value):
        self._replace_snapshot(glossary=value)

    @property
    def user_dictionary(self) -> Mapping[str, Any]:
        return self._snapshot.user_dictionary

    @user_dictionary.setter
    def user_dictionary(self, value):
        self._replace_snapshot(user_dictionary=value)

    @property
    def user_vocabulary(self) -> Mapping[str, Any]:
        return self._snapshot.user_vocabulary

    @user_vocabulary.setter
    def user_vocabulary(self, value):
        self._replace_snapshot(user_vocabulary=value)

    @property
    def _rewrite_rule_provenance(self) -> Mapping[str, tuple[str, ...]]:
        return self._snapshot.rewrite_rule_provenance

    @_rewrite_rule_provenance.setter
    def _rewrite_rule_provenance(self, value):
        self._replace_snapshot(rewrite_rule_provenance=value)

    def get_whisper_prompt(self, *, include_user_vocab: bool = False) -> str:
        """Supply short manufacturing prose instead of a list of keywords."""
        base = ("This is a manufacturing quality review. The team checks a test valve "
                "and records pressure in kilopascals (kPa).")
        if include_user_vocab:
            vocab = self.get_user_vocab_prompt("en")
            if vocab:
                return f"{base} {vocab}"
        return base

    def user_vocab_prompt_terms(self, lang: str) -> list[str]:
        """User-vocabulary term surfaces safe to inject into a Whisper
        initial_prompt for `lang`, capped small (list-attractor guard).

        Language safety is enforced HERE, not at the call site:
        - lang="en": entry `term` surfaces tagged en/any that contain no Hangul.
        - lang="ko": ONLY Hangul-safe surfaces — the entry's `ko` rendering, or
          the `term` itself when it is a Korean-language entry. Any surface
          containing an ASCII letter is dropped: English terms in a Korean
          Whisper prompt are a measured decode-poisoner (attractor loops).
        """
        data = self.user_vocabulary or {}
        entries = data.get("terms", []) or []
        try:
            cap = int(data.get("max_prompt_terms", USER_VOCAB_PROMPT_CAP_DEFAULT))
        except (TypeError, ValueError):
            cap = USER_VOCAB_PROMPT_CAP_DEFAULT
        cap = max(1, min(cap, USER_VOCAB_PROMPT_CAP_MAX))

        out: list[str] = []
        for e in entries:
            if not isinstance(e, Mapping):
                continue
            term = str(e.get("term", "")).strip()
            elang = str(e.get("lang", "en")).strip().lower() or "en"
            surface = ""
            if lang == "en":
                if elang in ("en", "any") and term and not _HANGUL_RE.search(term):
                    surface = term
            elif lang == "ko":
                ko = str(e.get("ko", "")).strip()
                if ko:
                    surface = ko
                elif elang in ("ko", "any"):
                    surface = term
                if surface and _ASCII_LETTER_RE.search(surface):
                    surface = ""  # hard guard: no ASCII into Korean prompts
            if surface:
                out.append(surface)
        return _dedup(out)[:cap]

    def get_user_vocab_prompt(self, lang: str) -> str:
        """One short PROSE sentence carrying the user-vocabulary terms for
        `lang`, or "" when there are none. Prose (not a bare token list) to
        avoid the measured list-attractor failure; the Korean form is a
        complete sentence ending in 다. and contains no ASCII letters."""
        terms = self.user_vocab_prompt_terms(lang)
        if not terms:
            return ""
        if lang == "en":
            if len(terms) == 1:
                return f"Participants also mention {terms[0]}."
            return (
                "Participants also mention "
                + ", ".join(terms[:-1])
                + f", and {terms[-1]}."
            )
        return ", ".join(terms) + " 관련 내용도 언급됩니다."

    def get_korean_whisper_prompt(self) -> str:
        """Supply short manufacturing prose instead of a list of keywords."""
        return (
            "오늘 품질 회의에서 체크밸브, 재검사, 상관관계, 스프링 힘, 누기 테스트를 논의합니다. "
            "초도가와 원가계산서, 해상 물류비, 양산 관리도 함께 검토합니다."
        )

    def _sorted_protected_terms(self) -> list[str]:
        return self._snapshot.sorted_protected_terms()

    def _sorted_glossary(self) -> list[tuple[str, str]]:
        return self._snapshot.sorted_glossary()

    def protect_request(
        self, text: str, direction: str | None = None
    ) -> TerminologyRequest:
        """Build immutable placeholder state for one translation request.

        `direction` is accepted for forward-compatibility but matching is
        direction-AGNOSTIC: for each glossary entry we tag whichever side
        (English en_term OR Korean ko_term) actually appears in the source.
        restore() then swaps the tag for the correct side per direction, so the
        glossary now works for ko-en as well as en-ko (FIX 6).
        """
        del direction
        # S0.002: capture the snapshot ONCE. Everything below reads from this
        # local, so a reload landing mid-build cannot split one request across
        # two glossary versions.
        snapshot = self._snapshot
        protected_map: dict[str, str] = {}
        glossary_map: dict[str, tuple[str, str]] = {}
        result = text

        protected, glossary, compiled = snapshot.compiled_matching
        for part in reversed(spelled_part_ids(text)):
            tag = f"[[P{len(protected) + len(protected_map)}]]"
            protected_map[tag] = part.value
            result = result[:part.span.start] + tag + result[part.span.end:]
        if os.environ.get("MALBIT_MT_LITERAL_MARKS", "1") == "1":
            def protect_mark(match):
                tag = f"[[P{len(protected) + len(protected_map)}]]"
                protected_map[tag] = match["label"]
                return match[0].removesuffix(match["label"]) + tag

            result = _LITERAL_MARK_RE.sub(protect_mark, result)
        candidates = compiled.candidates(text)
        for i in sorted(candidate for candidate in candidates if candidate < len(protected)):
            term = protected[i]
            pattern = _compile_term(term)
            tag = f"[[P{i}]]"
            if pattern.search(result):
                protected_map[tag] = term
                result = pattern.sub(tag, result)

        ko_only = snapshot.source_side_ko_only
        glossary_candidates = sorted({(candidate - len(protected)) // 2
                                      for candidate in candidates if candidate >= len(protected)})
        for i in glossary_candidates:
            en_term, ko_term = glossary[i]
            tag = f"[[G{i}]]"
            # 2026-08-06 audit: some entries may only match on their KOREAN
            # side. Their English key is either a homograph ("die") or the
            # gloss of shop-floor slang we want to understand but never emit.
            # Skipping the en-side probe leaves ko-en untouched and stops
            # en-ko from substituting the wrong word into real sentences.
            if str(en_term).casefold() not in ko_only:
                en_pat = _compile_term(en_term)
                if en_pat.search(result):
                    glossary_map[tag] = (en_term, ko_term)
                    result = en_pat.sub(tag, result)
                    continue
            ko_pat = _compile_term(ko_term)
            if ko_pat.search(result):
                glossary_map[tag] = (en_term, ko_term)
                result = ko_pat.sub(tag, result)

        return TerminologyRequest(
            protected_text=result,
            protected_map=MappingProxyType(protected_map),
            glossary_map=MappingProxyType(glossary_map),
            snapshot=snapshot,
        )

    def protect(self, text: str, direction: str | None = None) -> str:
        """Compatibility wrapper returning only the protected text.

        New concurrent code should retain the result of ``protect_request`` and
        pass it explicitly to ``restore``.
        """
        request = self.protect_request(text, direction)
        self._active_request.set(request)
        return request.protected_text

    def restore(
        self,
        translated: str,
        direction: str = "en-ko",
        request: TerminologyRequest | None = None,
    ) -> str:
        request = request if request is not None else self._active_request.get()
        result = translated

        for tag, term in request.protected_map.items():
            kind = _term_final_kind(term) if direction == "en-ko" else None
            for variant in _placeholder_variants(tag):
                if kind is not None and variant in result:
                    result = _repair_josa_after(result, variant, kind)
                result = result.replace(variant, term)

        for tag, (en_term, ko_term) in request.glossary_map.items():
            replacement = ko_term if direction == "en-ko" else en_term
            kind = _term_final_kind(replacement) if direction == "en-ko" else None
            raise_first = direction == "ko-en" and _capitalizable_term(replacement)
            for variant in _placeholder_variants(tag):
                if kind is not None and variant in result:
                    # The model picked a particle next to a tag, before it knew
                    # the term's final sound. Only repair that site.
                    result = _repair_josa_after(result, variant, kind)
                if raise_first and variant in result:
                    # A glossary term opening a sentence is capitalised; a
                    # protected term or a case-sensitive form never is.
                    result = re.sub(
                        re.escape(variant),
                        lambda m: (replacement[0].upper() + replacement[1:]
                                   if _starts_sentence(m.string, m.start()) else replacement),
                        result,
                    )
                result = result.replace(variant, replacement)

        result = scrub_placeholder_residue(result)
        if direction == "en-ko" and request.protected_map:
            result = _repair_josa(result, request.protected_map.values())
        return result

    def substitute_terms(self, text: str, direction: str = "en-ko") -> str:
        """Direct glossary substitution for engines that cannot use placeholder tags
        (e.g. Marian/OPUS-MT). Enforces canonical target terms when a source glossary
        term leaks through untranslated. Protected abbreviations are left untouched.
        """
        result = text
        snapshot = self._snapshot
        protected, glossary, compiled = snapshot.compiled_matching
        candidates = compiled.candidates(text)
        indices = sorted({(candidate - len(protected)) // 2
                          for candidate in candidates if candidate >= len(protected)})
        for index in indices:
            en_term, ko_term = glossary[index]
            if direction == "en-ko":
                if str(en_term).casefold() in snapshot.source_side_ko_only:
                    continue
                pattern = _compile_term(en_term)
                replacement = ko_term
            else:
                pattern = _compile_term(ko_term)
                replacement = en_term
            # Function replacement avoids backslash/group interpretation in the
            # substituted term.
            result = pattern.sub(lambda _m, r=replacement: r, result)
        return result

    def phonetic_candidates(self, text: str, *, limit: int = 8) -> list[tuple[str, str]]:
        """Suggestion-only canonical pairs for the request's compact MT suffix."""
        return self._snapshot.phonetic_index.query(text, limit=limit)

    def get_translation_context(self) -> str:
        examples = []
        for en, ko in list(self.glossary.items())[:10]:
            examples.append(f'  "{en}" → "{ko}"')
        if examples:
            return "Key terminology:\n" + "\n".join(examples)
        return ""

    def correct_pressure_units(self, text: str) -> str:
        """Return authoritative ASR text without changing a unit.

        The former context-based ``kg`` -> ``kPa`` repair was demonstrated to
        corrupt real mass statements in mixed pressure/mass utterances. Units
        and quantities are therefore suggestion-only until an acoustic
        alternative and calibrated confidence prove a replacement. Keep this
        method as a compatibility boundary for callers from the legacy
        release; it intentionally cannot be re-enabled by an environment flag.
        """
        return text

    @staticmethod
    def _rewrite_candidate_pattern(rule: dict[str, Any]) -> re.Pattern | None:
        src = str(rule.get("from", "")).strip()
        if not src:
            return None
        flags = 0 if rule.get("case_sensitive") else re.IGNORECASE
        try:
            if rule.get("regex"):
                return re.compile(src, flags)
            if rule.get("space_insensitive"):
                escaped = re.escape(src).replace(r"\ ", r"\s*")
                return re.compile(_LEFT_BOUND + escaped + _RIGHT_BOUND, flags)
            if (rule.get("source") == "user-confirmed" and rule.get("proper_noun")
                    and (not rule.get("case_sensitive") or re.search("[가-힣]", src))):
                return _compile_term(src, saved_name=True)
            return re.compile(_LEFT_BOUND + re.escape(src) + _RIGHT_BOUND, flags)
        except re.error:
            # A malformed candidate is never allowed to break authoritative
            # ASR finalization. Release glossary verification owns rejection of
            # malformed signed inputs; this is defense in depth for dev data.
            return None

    def audit_asr_rewrites(
        self, text: str, language: str = "en"
    ) -> list[dict[str, Any]]:
        """Return non-authoritative rewrite suggestions for an ASR final.

        Suggestions are computed against the immutable original input, never
        chained, and never fed back into ``normalize_asr_text``. Scores remain
        explicitly null because dictionary matching is not acoustic evidence
        and has no certified calibration. This makes absence of confidence
        machine-visible instead of inventing a probability.
        """
        source = text or ""
        suggestions: list[dict[str, Any]] = []
        seen: set[tuple[str, int, int, str]] = set()
        for rule in self.user_dictionary.get("corrections", []) or []:
            if not isinstance(rule, Mapping):
                continue
            rule_language = str(rule.get("lang", "any")).strip().lower() or "any"
            if rule_language not in ("any", language):
                continue
            replacement = str(rule.get("to", "")).strip()
            if not replacement:
                continue
            pattern = self._rewrite_candidate_pattern(rule)
            if pattern is None:
                continue
            signature = _rewrite_rule_signature(rule)
            rule_id = f"asr-rewrite-v1-{signature[:24]}"
            evidence = list(
                self._rewrite_rule_provenance.get(
                    signature, ("user_dictionary",)
                )
            )
            if rule.get("regex"):
                evidence.append("context")
            evidence = _dedup(evidence)
            for match in pattern.finditer(source):
                original = match.group(0)
                if original == replacement:
                    continue
                identity = (rule_id, match.start(), match.end(), replacement)
                if identity in seen:
                    continue
                seen.add(identity)
                suggestions.append(
                    {
                        "rule_id": rule_id,
                        "original": original,
                        "replacement": replacement,
                        "start": match.start(),
                        "end": match.end(),
                        "raw_score": None,
                        "calibrated_confidence": None,
                        "calibration_id": None,
                        "evidence": evidence,
                        "applied": False,
                    }
                )
        return sorted(
            suggestions,
            key=lambda suggestion: (
                suggestion["start"],
                suggestion["end"],
                suggestion["rule_id"],
            ),
        )

    def apply_proper_noun_corrections(
        self, text: str, language: str = "en", *, log: bool = True,
        allow_change: Callable[[str, str], bool] | None = None,
    ) -> str:
        """Apply the two explicitly safe deterministic correction classes.

        ``proper_noun: true`` covers exact name corrections. The narrower
        ``protected_identifier: true`` covers an observed ASR surface that can
        only denote a protected manufacturing identifier in its bounded
        context (for example ``IETF 16949`` -> ``IATF 16949``).
        ``context_bound_repair: true`` covers a certain misheard Korean surface
        whose regex is itself bound by lookbehind/lookahead to the only context
        in which it can be that error (for example ``5링`` only before ``안착``).
        All markers are opt-in per rule; an ordinary dictionary entry remains a
        suggestion. The decoder's own text is kept by the caller as ``raw_text``.

        2026-08-03: `normalize_asr_text` is deliberately fail-closed (see its
        docstring) because most correction classes in this dictionary --
        numbers, units, old/new-version semantics, multi-token semantic
        rewrites -- are NOT safe to apply blindly to an authoritative
        transcript. A correctly-identified proper noun or protected identifier
        is different: it has no valid alternate meaning within the rule's exact
        boundary/context, so silently canonicalizing it loses nothing the way
        rewriting "3" to "the" could. This is a narrow, EXPLICIT exception to
        that policy, not a reversal of it -- every other rule class stays
        suggestion-only via audit_asr_rewrites.

        Applied only to already-decoded, already-final ASR text (the caller
        gates this to `final`; never drafts, never mid-utterance partials).
        Report only the count so names stay out of diagnostic logs.
        """
        source = text or ""
        if not source:
            return source
        rules = [
            rule
            for rule in (self.user_dictionary.get("corrections", []) or [])
            if isinstance(rule, Mapping)
            and (
                rule.get("proper_noun")
                or rule.get("protected_identifier")
                or rule.get("context_bound_repair")
            )
        ]
        # Longest source pattern first: a two-word mishearing ("insee
        # controls") must be corrected as a unit before a shorter bare-token
        # rule ("incee" alone) can fire inside it and lose the second word's
        # canonical capitalization.
        rules.sort(key=lambda r: len(str(r.get("from", ""))), reverse=True)
        rules = [rule for rule in rules
                 if (str(rule.get("lang", "any")).strip().lower() or "any") in ("any", language)]
        saved_spellings = {
            str(rule.get("to", "")).strip() for rule in rules
            if rule.get("source") == "user-confirmed" and rule.get("proper_noun")
        } - {""}
        spelling_patterns = [(name, _compile_term(name, saved_name=True)) for name in sorted(saved_spellings)]
        result = source
        applied = 0
        for rule in rules:
            replacement = str(rule.get("to", "")).strip()
            if not replacement:
                continue
            pattern = self._rewrite_candidate_pattern(rule)
            if pattern is None:
                continue

            # A saved correction may lead to a spelling that another row would
            # change again. Keep a confirmed name intact across calls and keep
            # shorter aliases from rewriting the inside of a confirmed compound.
            confirmed = []
            if rule.get("source") == "user-confirmed" and rule.get("proper_noun") and pattern.search(result):
                # A literal ASCII spelling cannot match ASCII text that
                # lacks it after case folding. Keep Unicode case matching
                # and all boundary checks under the same regex.
                folded = result.lower() if result.isascii() else None
                confirmed = [
                    (m.start(), m.end(), name)
                    for name, pattern in spelling_patterns
                    if folded is None or not name.isascii() or name.lower() in folded
                    for m in pattern.finditer(result)
                ]

            def _sub(match: "re.Match", _replacement: str = replacement) -> str:
                nonlocal applied
                if any(left <= match.start() and match.end() <= right
                       and (match.span() != (left, right) or _replacement != name)
                       for left, right, name in confirmed):
                    return match.group(0)
                if allow_change and not allow_change(match.group(0), _replacement):
                    return match.group(0)
                if log:
                    applied += 1
                return _replacement

            previous_count = applied
            updated = pattern.sub(_sub, result)
            if (updated != result and rule.get("source") == "user-confirmed"
                    and not preserves_name_facts(result, updated)):
                applied = previous_count
                continue
            result = updated
        if applied:
            print(f"[terminology] safe identifier corrections applied: {applied}", flush=True)
        return result

    def normalize_asr_text(self, text: str, language: str = "en") -> str:
        """Normalize only a representation proven to preserve meaning.

        Dictionary entries remain available to the forthcoming structured
        rewrite-audit/suggestion layer, but none may silently mutate an
        authoritative transcript. The current dictionaries include observed
        unsafe classes: numbers, units, old/new version semantics, names,
        parts/acronyms, actors/actions/objects and multi-token semantic
        rewrites. NFC is the sole automatic operation because it only selects
        the canonical Unicode representation of the same text.

        ``language`` is retained for API compatibility and for the later
        suggestion audit; it does not weaken this fail-closed policy.
        """
        del language
        return unicodedata.normalize("NFC", text or "")


def run_dictation_cleanup(source, destination):
    """Apply the current persisted snapshot to one parent-owned pipe request."""
    max_frame_bytes = 128 * 1024
    max_text_bytes = 16 * 1024
    languages = {"ko-KR": "ko", "en-US": "en"}
    try:
        payload = source.read(max_frame_bytes + 1)
        if len(payload) > max_frame_bytes:
            return 2
        request = json.loads(payload)
        if not isinstance(request, dict) or request.keys() != {"request_id", "locale", "text"}:
            return 2
        request_id, locale, text = request["request_id"], request["locale"], request["text"]
        if (
            not isinstance(request_id, str)
            or not (0 < len(request_id) <= 36 and request_id.isascii())
            or not isinstance(locale, str)
            or locale not in languages
            or not isinstance(text, str)
            or not (0 < len(text.encode()) <= max_text_bytes and text.strip())
        ):
            return 2
        result = TerminologyEngine().apply_proper_noun_corrections(text, languages[locale], log=False)
        if not (0 < len(result.encode()) <= max_text_bytes and result.strip()):
            return 2
        reply = {"type": "dictation_cleanup_result_v1", "request_id": request_id, "text": result}
        destination.write(json.dumps(reply, ensure_ascii=False).encode("utf-8"))
        destination.flush()
    except Exception:
        # Neither wire content nor exception text belongs in diagnostics.
        return 2
    return 0
