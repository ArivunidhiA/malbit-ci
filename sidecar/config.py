"""
Optional user config file for the sidecar.

Contract (fixed — the frontend/packaging build against these exact semantics):
- Path: ~/Library/Application Support/Malbit/config.json, overridable with the
  MALBIT_CONFIG_PATH env var (used by tests and custom setups).
- Shape: a flat JSON object. Every key starting with "MALBIT_" whose value is a
  STRING is applied via os.environ.setdefault(key, value) — so real environment
  variables always win over the file.
- Missing file / unreadable file / invalid JSON / non-dict top level are all
  silently ignored (the sidecar must never fail to boot because of the config).
- The fixed sidecar-owned `config.json.capture-batching.json` sibling contains
  only `{"enabled": boolean}`. It supplies an acknowledged local preference
  ahead of the legacy config key. Capture batching does not read environment flags.
- An optional `config.json.counterparty.local.json` sibling holds private
  generated-document redaction rules, correction evidence names and legacy
  roster key mappings.
  Production document generation requires this policy. An explicit empty
  `redactions` list is allowed when no private aliases apply.

load() MUST run before the other sidecar modules are imported: most MALBIT_*
flags (stt.py / translate.py / main.py / speaker.py ...) are read at module
IMPORT time, so a late load would silently do nothing. main.py therefore calls
load() at the very top, before importing stt/translate/etc.

100% local: this module only reads a local file and mutates os.environ.
"""

import json
from functools import lru_cache
import os
from pathlib import Path
import re
import tempfile
import threading

from malbit_config import config_path
from startup_context import get_startup_context
from platform_paths import PRIVATE_STORE_PATH_OVERRIDES, refuse_isolated_owner_glossary, refuse_isolated_owner_path

_TEST_DATA_PATHS = dict(
    PRIVATE_STORE_PATH_OVERRIDES,
    MALBIT_APPLICATION_SUPPORT_DIR=".",
    MALBIT_RECORDINGS_DIR="recordings",
)

# Saved post-job preferences recognized by public builds and tracked by the
# feature catalog. Each job reads its own preference directly from the file.
PRODUCTION_CONFIG_ALLOWLIST = {
    "MALBIT_POST_MINUTES",
    "MALBIT_POST_OPEN_ITEMS",
    "MALBIT_ARCHIVE_REGEN",
    "MALBIT_VAD_RECOVERY",
    "MALBIT_MEETING_MEMORY",
}
# The typed loader can read the legacy translation-model preference without
# copying it into the environment reserved for the strict launcher pin.
# 2026-08-20 (HANDOFF.md action item A, catalog item 62): MALBIT_ARCHIVE_REGEN
# is the one master flag archive_regen.py's own archive_regen_enabled() reads
# (see that function's docstring) -- a real, user-facing opt-in (does this
# meeting get a second, re-decoded transcript file at Stop) belongs here for
# the same reason MALBIT_TERM_LEARN does below. MALBIT_ARCHIVE_EAGER is
# deliberately NOT added alongside it: this catalog item's own text names
# that flag as a second gap to close, by analogy with MALBIT_DIARIZE_EAGER,
# but no such flag exists anywhere in the actual code (grepped clean across
# sidecar/) -- archive_regen's job is measurably heavier than diarization
# (a full re-decode, not a clustering pass), so building a battery-eager
# admission path for it now would be a new, unmeasured feature invented to
# fill a gap that turned out not to exist, not "wiring an existing gap".
# Archive stays AC-gated-only by default, the same conservative default
# "minutes" already uses outside its own bespoke hot window.
# 2026-08-19/20 (Plan 14, self-learning glossary, WP-G3): MALBIT_TERM_LEARN
# gates the inline-at-seal term-candidate detector AND the confirmation
# prompt it can push -- a real, visible product surface a user should be
# able to opt in/out of via ordinary preferences, the same reasoning every
# other user-facing behavior toggle in this set already carries. Detection
# itself writes only to term_candidates.local.json (never a base glossary
# file); the flag does not change that -- it only controls whether detection
# runs at all.
# Be precise about what that buys, because the loop below only consults this
# set when MALBIT_PRODUCTION == "1": in a SIGNED PRODUCTION BUILD the config
# file cannot set either key. In a developer run (`python3 sidecar/main.py`,
# which does not set MALBIT_PRODUCTION) the allowlist is not enforced for ANY
# key, so config.json can still set them there -- exclusion from this set is a
# production control, not a universal one. Widening it to always-on is a
# change to every key's behaviour and belongs to whoever owns this loop, not
# to B-2; `session_context.configured_retention()` is the defence that holds
# either way, because it fails toward keeping.
# 2026-08-04 (F2): MALBIT_MINUTES_DIR and MALBIT_MINUTES_MODEL are
# deliberately NOT here -- paths/model identities are launcher-controlled
# per the file header comment above, same reasoning as every other
# *_DIR/*_MODEL setting already absent from this set.
# 2026-08-04 (F3): same reasoning for MALBIT_OPEN_ITEMS_MODEL and
# MALBIT_OPEN_ITEMS_DIR -- absent on purpose.
# 2026-08-20 (EX-2, cross-meeting memory): MALBIT_MEETING_MEMORY is the one
# master flag meeting_memory.py's own meeting_memory_enabled() reads (see
# that function's docstring) -- a real, user-facing opt-in (does a meeting
# get written into the cross-meeting "what was discussed, and when" SQLite
# store at Stop) belongs here for the same reason MALBIT_ARCHIVE_REGEN/
# MALBIT_TERM_LEARN do above. Default "0"/off: with it unset,
# `session_recovery.py`'s seal-time seed writes `post_jobs["meeting_memory"]
# = "disabled"` and `post_job_runner.run_meeting_memory` no-ops even if
# invoked directly by hand -- `meeting_memory.populate_from_session` (the
# one function that opens/creates the database) is never called either way,
# so with the flag off this feature's on-disk footprint is exactly zero: no
# directory created, no file touched, no `meeting-memory.db` written
# anywhere (see that module's own docstring: "Calling nothing in this
# module ... leaves zero footprint"). Checking the flag itself costs
# nothing new -- `meeting_memory_enabled()` reads the saved preference, no
# different from `archive_regen_enabled()`/`vad_recovery_enabled()` being
# checked on every Stop regardless of their own flags.
# MALBIT_MEETING_MEMORY_MODEL/MALBIT_MEETING_MEMORY_PATH are
# deliberately NOT here -- model identity and storage path are
# launcher-controlled per the file header comment above, same reasoning as
# every other *_MODEL/*_PATH setting already absent from this set (compare
# MALBIT_MINUTES_MODEL/MALBIT_MINUTES_DIR's own omission a few lines below).
# 2026-08-20 (EX-2, cross-meeting memory, same wave as MALBIT_MEETING_MEMORY
# just above): MALBIT_MEETING_MEMORY_CHAT is a SEPARATE master flag -- it
# does not gate whether meeting_memory rows are ever written (that's
# MALBIT_MEETING_MEMORY alone), only whether protocol_handlers.py's
# _chat_corpus() ever offers already-written rows to the existing cited-chat
# feature as retrievable evidence. Kept as its own flag rather than folded
# into MALBIT_MEETING_MEMORY so the store can be populated and inspected
# (e.g. via a future CLI) well before anyone opts into surfacing it through
# chat -- the same incremental-rollout reasoning MALBIT_SPEAKER_CONDITIONED_
# RESAMPLE's separation from MALBIT_SPEAKER_V2 above already established in
# this file. Default "0"/off: with it unset, `_chat_corpus()`'s
# meeting_memory block never runs (a single `and os.environ.get(...) == "1"`
# guard), so cited-chat/citations behavior is byte-identical to before this
# flag existed -- proven by diffing the exact set of passing test names
# before and after, not just counts (see MASTER_CHECKLIST_2026-08-06.md's
# "Wave 10" entry).


_DOCUMENT_NAMING_KEYS = ("MALBIT_DOC_COMPANY", "MALBIT_DOC_PROJECT_CODE")


def _read_local_config(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as file:
            refuse_isolated_owner_glossary(file)
            data = json.load(file)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def saved_post_job_preference(key: str) -> str | None:
    value = _read_local_config(config_path()).get(key)
    return value if isinstance(value, str) else None


@lru_cache(maxsize=8)
def _read_counterparty_policy(path: Path, _revision: tuple[int, ...]):
    with path.open(encoding="utf-8") as stream:
        refuse_isolated_owner_glossary(stream)
        raw = stream.read(65_537)
    if len(raw) > 65_536:
        raise ValueError("counterparty policy exceeds the size limit")
    policy = json.loads(raw)
    if not isinstance(policy, dict) or policy.keys() - {
        "redactions", "organization_names", "legacy_roster_keys",
    }:
        raise ValueError("invalid counterparty policy")
    rules = policy.get("redactions", [])
    roster_keys = policy.get("legacy_roster_keys", {})
    names = policy.get("organization_names", [])
    if not isinstance(rules, list) or len(rules) > 128 or not isinstance(roster_keys, dict):
        raise ValueError("invalid counterparty policy")
    if (not isinstance(names, list) or len(names) > 128
            or any(not isinstance(name, str) or not name.strip() or len(name) > 256
                   for name in names)):
        raise ValueError("invalid counterparty organization names")
    for role, key in roster_keys.items():
        if (role not in {"customer", "team"} or not isinstance(key, str)
                or not re.fullmatch(r"MALBIT_MINUTES_[A-Z0-9_]+_NAMES", key)):
            raise ValueError("invalid legacy roster key")
    patterns = []
    for rule in rules:
        if not isinstance(rule, dict) or rule.keys() != {"literal", "replacement", "match"}:
            raise ValueError("invalid counterparty redaction rule")
        literal, replacement, mode = rule["literal"], rule["replacement"], rule["match"]
        if (not isinstance(literal, str) or not literal.strip() or len(literal) > 256
                or not isinstance(replacement, str) or len(replacement) > 256
                or mode not in ("word", "substring")):
            raise ValueError("invalid counterparty redaction rule")
        pattern = re.escape(literal)
        if mode == "word":
            pattern = r"(?<!\w)" + pattern + r"(?!\w)"
        patterns.append((re.compile(pattern, re.IGNORECASE if mode == "word" else 0), replacement))
    return tuple(patterns), roster_keys, frozenset(names)


def _counterparty_policy():
    path = Path(f"{config_path()}.counterparty.local.json")
    refuse_isolated_owner_path(path)
    try:
        stat = path.stat()
    except FileNotFoundError:
        if os.environ.get("MALBIT_PRODUCTION") == "1" and not get_startup_context().isolate_owner_data:
            raise ValueError("a local counterparty policy is required for production documents") from None
        return (), {}, frozenset()
    return _read_counterparty_policy(path, (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size))


def minutes_rosters() -> tuple[frozenset[str], frozenset[str]]:
    data = _read_local_config(config_path())
    _, legacy_keys, _ = _counterparty_policy()

    def names(key, role):
        value = data.get(key, data.get(legacy_keys.get(role)))
        if not isinstance(value, str):
            return frozenset()
        return frozenset(name.strip() for name in value.split(",") if name.strip())

    return (
        names("MALBIT_MINUTES_CUSTOMER_NAMES", "customer"),
        names("MALBIT_MINUTES_TEAM_NAMES", "team"),
    )


def load() -> dict:
    """Apply the config file's MALBIT_* string values into os.environ.

    Returns the {key: value} mapping of settings actually APPLIED (i.e. keys
    that were not already present in the environment). Returns {} for a
    missing/invalid/non-dict files with no valid batching preference. Never raises.
    """
    if os.environ.get("MALBIT_PRODUCTION") == "1":
        return {}

    path = config_path()
    data = _read_local_config(path)
    test_scratch = os.environ.get("_MALBIT_PYTEST_SCRATCH_ROOT")
    isolate_inherited_paths = (
        test_scratch
        and os.path.abspath(path) == os.environ.get("_MALBIT_PYTEST_CONFIG_FILE")
    )
    applied: dict = {}
    # Item 26 (17 Aug audit): keys config.json wants to set but that a
    # PRE-EXISTING environment variable (a stale shell export, a leftover
    # `set_artifacts` in a long-lived dev process, ...) is shadowing with a
    # DIFFERENT value for this process's entire life -- see the print below.
    shadowed: list = []
    for key, value in data.items():
        if key == "MALBIT_RECORDINGS_DIR" and get_startup_context().transport.recordings_dir:
            continue
        if key == "MALBIT_APPLICATION_SUPPORT_DIR" and get_startup_context().transport.application_support_dir:
            continue
        if key in {
            "MALBIT_DEBUG", "MALBIT_DIARIZE", "MALBIT_ECHO_GATE", "MALBIT_MIC_VPIO",
            "MALBIT_PRIMARY_LANG", "MALBIT_TRANSLATION_MODEL", "MALBIT_VAD_SILERO_THRESHOLD",
            "MALBIT_MEETING_EXPORT", "MALBIT_NOTES_EXPORT", "MALBIT_SPEAKER_DIR",
            "MALBIT_LEAN", "MALBIT_PARTIAL_INTERVAL", "MALBIT_QUIET_MODE", "MALBIT_SAVE_CLIPS",
            "MALBIT_UNIT_AUTOCORRECT", "MALBIT_DELIV_NUM_PREDICT_CAP",
            "MALBIT_DELIV_GPU_BUDGET_TOKSEC",
            "MALBIT_DIARIZE_BACKEND", "MALBIT_DIARIZE_MAX_SPEAKERS", "MALBIT_DIARIZE_MIN_SPEAKERS",
        }:
            continue
        # Summary policy and startup process paths belong to the launcher.
        if key in (
            "MALBIT_AUTO_SUMMARY", "MALBIT_STARTUP_CONTEXT", "MALBIT_CAPTURE_LIVE_BATCH",
            "MALBIT_NATIVE_HELPER_DIR",
            "MALBIT_POST_MINUTES", "MALBIT_POST_OPEN_ITEMS",
            "MALBIT_ARCHIVE_REGEN", "MALBIT_VAD_RECOVERY", "MALBIT_MEETING_MEMORY",
            # Retired controls can still exist in older development config files.
            "MALBIT_INSECURE", "MALBIT_TEST_MODE", "MALBIT_STORAGE_PROFILE",
            "MALBIT_STORAGE_KEY_HEX",
            "MALBIT_SESSION_FORMAT", "MALBIT_STREAMING_MT",
            "MALBIT_STREAMING_MT_DIRECTIONS", "MALBIT_QE_GATE",
            "MALBIT_MT_MEMORY_FUZZY", "MALBIT_CAPTURE_SPOOL_PATH",
            "MALBIT_CAPTURE_TRACE_PATH", "MALBIT_EVAL_TRACE",
            "MALBIT_SCREEN_NAMES_FPS", "MALBIT_SCREEN_NAMES_DEBUG_DUMP",
            "MALBIT_PROCESS_OWNERSHIP_MANIFEST",
            *_DOCUMENT_NAMING_KEYS, "MALBIT_DOC_LANGS",
        ):
            continue
        if not isinstance(key, str) or not key.startswith("MALBIT_"):
            continue
        if not isinstance(value, str):
            # Only string values are applied (env vars are strings); numbers /
            # booleans / nested objects are ignored rather than coerced.
            continue
        # Real env var wins: only set (and report as "applied") when the key
        # isn't already present. (Equivalent to os.environ.setdefault(key,
        # value), spelled out so we can also track which keys we changed.)
        if key not in os.environ:
            path_leaf = (_TEST_DATA_PATHS.get(key.upper() if os.name == "nt" else key)
                         if isolate_inherited_paths else None)
            if path_leaf is not None and value:
                value = os.path.join(test_scratch, path_leaf)
            os.environ[key] = value
            applied[key] = value
        elif os.environ[key] != value:
            shadowed.append(key)
    if applied:
        print(f"[config] applied {len(applied)} setting(s) from {path}", flush=True)
    if shadowed:
        # Previously silent (RE_AUDIT item 26): a value edited in config.json
        # -- including via this module's own save_artifact_choice() below --
        # has NO EFFECT until the process restarts, because something already
        # set the environment variable first. Surfacing it here puts the
        # explanation in the sidecar's own stdout/post-jobs.log instead of
        # leaving "I changed the setting and nothing happened" unexplained.
        print(
            f"[config] {len(shadowed)} setting(s) in {path} are shadowed by "
            "a pre-existing environment variable and had NO EFFECT this "
            "run: " + ", ".join(sorted(shadowed)),
            flush=True,
        )
    return applied


# --------------------------------------------------------------------------
# Shared export-filename convention (F3, 2026-08-04). A deployment's own
# naming choice -- e.g. DemoSupplier's "DemoSupplier-CMF-MoM-20260804.docx" for a document
# they intend to hand a customer as-is, no manual renaming -- lives entirely
# in config.json (MALBIT_DOC_*) and is NEVER hardcoded here: this module
# ships silent by default, so a public build or a different company sees
# today's generic, title-based filenames unless they opt into their own
# company/project convention.
# --------------------------------------------------------------------------

# document_kind -> the short code the naming convention uses for it.
DOCUMENT_CODES = {"minutes": "MoM", "open_items": "OpenItems"}


def document_stem(document_kind: str, *, date: str, fallback_stem: str) -> str:
    """The filename stem (no extension) for a generated document.

    "{Company}-{ProjectCode}-{Document}-{yyyymmdd}" (e.g.
    "DemoSupplier-CMF-MoM-20260804") when the owner has configured BOTH
    MALBIT_DOC_COMPANY and MALBIT_DOC_PROJECT_CODE; otherwise `fallback_stem`
    unchanged -- today's generic, title-based naming, for anyone who never
    sets those two. `document_kind` must be a DOCUMENT_CODES key.
    """
    data = _read_local_config(config_path())
    company, project = (data.get(key) for key in _DOCUMENT_NAMING_KEYS)
    if isinstance(company, str) and isinstance(project, str) and company.strip() and project.strip():
        compact_date = date.replace("-", "")
        return f"{company.strip()}-{project.strip()}-{DOCUMENT_CODES[document_kind]}-{compact_date}"
    return fallback_stem


def unique_path(directory: str, stem: str, ext: str) -> str:
    """`directory/stem.ext`, or `directory/stem-2.ext`, `-3`, ... if that
    already exists. Shared by minutes.py and the open-items Excel export so
    two meetings that would otherwise generate the identical filename (e.g.
    same day, same configured company/project, per document_stem() above)
    never silently overwrite each other."""
    candidate = os.path.join(directory, f"{stem}.{ext}")
    n = 2
    while os.path.exists(candidate):
        candidate = os.path.join(directory, f"{stem}-{n}.{ext}")
        n += 1
    return candidate


def scrub_counterparty_name(text: str) -> str:
    """Apply the local privacy policy to generated documents."""
    if not text:
        return text
    patterns, _, _ = _counterparty_policy()
    for pattern, replacement in patterns:
        text = pattern.sub(lambda _: replacement, text)
    return text


def has_configured_counterparty_particle(source: str) -> bool:
    """Recognize Korean organization grammar for explicitly configured names."""
    try:
        _, _, configured = _counterparty_policy()
    except (OSError, ValueError):
        return False
    return any(
        re.search(r"(?<!\w)" + re.escape(name) + r"(?:에서|측|사)", source)
        for name in configured
    )


# --------------------------------------------------------------------------
# Document language (2026-08-06, owner-directed). One setting for every
# AUTHORED document rather than a flag per feature: a user who sends a
# bilingual tracker and an English-only minutes doc from the same meeting has
# shipped an incoherent packet, and three keys that can disagree is how that
# happens.
#
# Exactly what "authored" covers, because this comment used to name four
# artifacts while one of them read the setting (2026-08-07):
#
#   minutes      minutes.write_docx                  yes
#   open items   open_items.export_xlsx              yes
#   summary      meeting_export.project_summary      yes
#   notes        notes_export                        NO -- and correctly so
#   transcript   meeting_export.project_transcript   NO -- and correctly so
#
# Notes are text the USER TYPED. Running them through a translator would
# replace someone's own words with a machine's rendering of them, which is a
# different act from choosing what language this app writes IN. The Settings
# help text has always said "minutes, open items and summaries" and never
# claimed notes; this comment was the thing out of step.
#
# The transcript is excluded for the same reason stated on screen -- "the
# transcript always keeps what was actually said". It is a record of speech,
# and the owner's fallback for a bad transcript is re-listening against it.
#
# The en->ko machinery the three authored artifacts share lives in
# `doc_language.py`; the setting itself lives here because it is a setting.
#
# Ships defaulting to "en" -- the project's standing rule is that new behavior
# defaults to baseline, and today's baseline is English-only by explicit
# construction in every extraction prompt. "en+ko" is the better PRODUCT
# default (it is the version that demonstrably circulated, and bilingual is
# self-checking: a Korean reader catches a mistranslation for free) and should
# become the default once the en->ko document path is verified end to end.
#
# A note on "ko" specifically: the tracker is number-dense, and the 2026-08-06
# audit measured numbers/units fidelity at 70% and domain term-recall at 81%.
# Korean-only removes the reader's only means of catching a drifted number, so
# it is offered but should never be the default for a customer-facing document.
# --------------------------------------------------------------------------

DOC_LANG_CHOICES = ("en", "ko", "en+ko")


_DOCUMENT_LANGUAGE_OVERRIDE: tuple[str, str] | None = None


def document_langs() -> str:
    """Resolve the current export choice or its persisted legacy value."""
    path = config_path()
    if _DOCUMENT_LANGUAGE_OVERRIDE is not None and _DOCUMENT_LANGUAGE_OVERRIDE[0] == path:
        return _DOCUMENT_LANGUAGE_OVERRIDE[1]
    value = _read_local_config(path).get("MALBIT_DOC_LANGS")
    value = value.strip().lower() if isinstance(value, str) else ""
    return value if value in DOC_LANG_CHOICES else "en"


def set_document_langs(value: str, *, persist: bool = True) -> str:
    """Apply an explicit export choice and preserve it for detached jobs."""
    global _DOCUMENT_LANGUAGE_OVERRIDE
    value = value if value in DOC_LANG_CHOICES else "en"
    _DOCUMENT_LANGUAGE_OVERRIDE = (config_path(), value)
    if persist and not _save_config_patch({"MALBIT_DOC_LANGS": value}):
        print("[config] document language is applied but could not be saved", flush=True)
    return value


# --------------------------------------------------------------------------
# What this meeting produces (2026-08-06, owner-directed).
#
# The insight is organisational, not technical: "it's only the PM's work to
# make the meeting minutes. If everyone gets it it will cause confusion."
# Exactly right. Five people in one meeting each running Malbit produces five
# minutes documents for one meeting, and now the team has to work out which is
# the real one. Generating an artifact nobody asked for is not a free feature;
# it is a document somebody has to reconcile.
#
# So each artifact is independently switchable. These are the flags that
# already existed -- this block is the vocabulary that makes them a coherent
# CHOICE rather than six unrelated environment variables:
#
#   summary     MALBIT_AUTO_SUMMARY      on   the meeting's own recap
#   minutes     MALBIT_POST_MINUTES      off  the PM's formal .docx
#   open_items  MALBIT_POST_OPEN_ITEMS   off  the tracker
#   notes       MALBIT_NOTES_EXPORT      on   your own typed notes
#   documents   MALBIT_MEETING_EXPORT    on   transcript + summary into the folder
#
# Audio is deliberately NOT in this set. MALBIT_KEEP_SESSION_WAV governs the
# recording itself, and losing it is categorically different from skipping a
# generated document: every other artifact can be regenerated from the audio,
# and the audio can only be regenerated by holding the meeting again. It stays
# a separate, deliberate decision rather than one checkbox among six.
#
# The three named ROLES below are presets over these same flags -- a starting
# point, not a new concept the rest of the system has to understand. Whatever
# the user lands on is stored as the individual flags, so every code path keeps
# reading exactly what it read before.
# --------------------------------------------------------------------------

ARTIFACT_FLAGS = {
    "summary": "MALBIT_AUTO_SUMMARY",
    "minutes": "MALBIT_POST_MINUTES",
    "open_items": "MALBIT_POST_OPEN_ITEMS",
    "notes": "MALBIT_NOTES_EXPORT",
    "documents": "MALBIT_MEETING_EXPORT",
}

# participant: read the room, keep nothing beyond the session's own record.
# notetaker:   your own recap and notes, but nothing the team must reconcile.
# owner:       the person who actually owns the minutes for this meeting.
#
# 2026-08-07: this table has no production caller and that is the right
# answer, not a gap to close. A role is a UI affordance -- three buttons that
# set five switches -- and the sidecar's contract is the five switches: the
# frontend sends `set_artifacts` with the resolved map, so nothing here ever
# has to expand a role name. Publishing roles over the wire would add a
# concept to the protocol for no consumer, which is exactly what the block
# above says the roles must not become.
#
# What it DID need was a pin. The same three presets are hand-written a second
# time as `ROLE_PRESETS` in `src/components/SettingsPanel.tsx`, and until now
# nothing held the copies together -- the drift class that has already bitten
# this repo (`lang` vs `language`, AUDIT §3.4). This table is the normative
# one, because the artifact vocabulary it is built from (ARTIFACT_FLAGS,
# artifact_enabled, apply_artifact_choice) and the reasoning behind it both
# live here; the frontend's copy is a rendering of it.
# `src/lib/artifactRoles.test.ts` reads both definitions out of the source and
# fails when they disagree, so a preset changed on one side cannot ship alone.
ARTIFACT_ROLES = {
    "participant": {"summary": False, "minutes": False, "open_items": False,
                    "notes": False, "documents": False},
    "notetaker": {"summary": True, "minutes": False, "open_items": False,
                  "notes": True, "documents": True},
    "owner": {"summary": True, "minutes": True, "open_items": True,
              "notes": True, "documents": True},
}


_EXPORT_CHOICES = frozenset({"notes", "documents"})
_live_artifact_choices: dict[str, bool] = {}
_live_summary_choice: bool | None = None


def summary_seed_enabled() -> bool:
    """Whether Stop seeds the summary: the Settings tick if one was sent this
    run (the frontend replays it on every connect), else the startup policy."""
    if _live_summary_choice is not None:
        return _live_summary_choice
    return get_startup_context().auto_summary


def artifact_enabled(name: str) -> bool:
    """Return the effective choice used by the writer and authorization gate."""
    key = ARTIFACT_FLAGS[name]
    if name == "summary":
        return get_startup_context().auto_summary
    if name in _live_artifact_choices:
        return _live_artifact_choices[name]
    if name in _EXPORT_CHOICES:
        stored = _read_local_config(config_path()).get(key, True)
        return stored not in (False, "0", "false", "False")
    stored = _read_local_config(config_path()).get(key, False)
    return stored is True or (isinstance(stored, str) and stored not in ("0", "false", "False"))


def apply_artifact_choice(choice: dict) -> dict:
    """Apply a {name: bool} choice to the running process. Returns what was
    applied, so a caller can log or echo it. Unknown names are ignored rather
    than raising: a newer frontend must not be able to crash the sidecar."""
    applied = {}
    global _live_summary_choice
    for name, enabled in (choice or {}).items():
        if name == "summary":
            # Remember the tick for the Stop-time seed (summary_seed_enabled);
            # the reported/saved value stays the effective startup policy.
            _live_summary_choice = bool(enabled)
            applied[name] = artifact_enabled(name)
            continue
        if name not in ARTIFACT_FLAGS:
            continue
        _live_artifact_choices[name] = bool(enabled)
        applied[name] = bool(enabled)
    return applied


def capture_batching_path() -> str:
    """A fixed sidecar-owned sibling, outside native config merge writers."""
    return config_path() + ".capture-batching.json"


_CAPTURE_BATCHING_LOCK = threading.Lock()


@lru_cache(maxsize=16)
def _read_capture_batching(path: str) -> bool:
    for candidate, sibling in ((path, True), (path.removesuffix(".capture-batching.json"), False)):
        try:
            with open(candidate, encoding="utf-8") as source:
                refuse_isolated_owner_glossary(source)
                value = json.load(source)
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(value, dict):
            continue
        if sibling:
            if set(value) == {"enabled"} and type(value["enabled"]) is bool:
                return value["enabled"]
        elif isinstance(value.get("MALBIT_CAPTURE_LIVE_BATCH"), str):
            return value["MALBIT_CAPTURE_LIVE_BATCH"] == "1"
    return True


def capture_batching_enabled() -> bool:
    """Read the acknowledged local choice, with legacy config migration."""
    with _CAPTURE_BATCHING_LOCK:
        return _read_capture_batching(capture_batching_path())


def save_capture_batching(enabled: bool) -> None:
    """Persist one acknowledged preference before publishing it to this process.

    A unique sibling file avoids reusing another writer's temporary pathname.
    """
    if type(enabled) is not bool:
        raise ValueError("capture batching must be a boolean")
    path = capture_batching_path()
    with _CAPTURE_BATCHING_LOCK:
        _read_capture_batching(path)
    refuse_isolated_owner_path(path)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                         prefix=".capture-batching-", delete=False) as target:
            temporary = target.name
            json.dump({"enabled": enabled}, target, sort_keys=True)
            target.write("\n")
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, path)
        temporary = None
        # Reuse the journal's strict POSIX/Win32 name barrier; ordinary
        # os.open(directory) is not a supported Windows directory handle.
        from session_recovery import _fsync_directory
        try:
            _fsync_directory(directory)
        except OSError as exc:
            raise OSError("Capture batching save was not acknowledged. Its restart value may have changed; reopen Settings after restarting the engine.") from exc
        with _CAPTURE_BATCHING_LOCK:
            _read_capture_batching.cache_clear()
    finally:
        if temporary is not None:
            os.unlink(temporary)


def save_artifact_choice(applied: dict) -> bool:
    """Atomically preserve the resolved artifact choice beside other preferences."""
    patch = {
        ARTIFACT_FLAGS[name]: "1" if enabled else "0"
        for name, enabled in (applied or {}).items() if name in ARTIFACT_FLAGS
    }
    return _save_config_patch(patch)


def _save_config_patch(patch: dict) -> bool:
    """Preserve existing fields and publish one complete local config update."""
    path = config_path()
    try:
        with open(path, "r", encoding="utf-8") as f:
            refuse_isolated_owner_glossary(f)
            data = json.load(f)
        if not isinstance(data, dict):
            data = {}
    except FileNotFoundError:
        data = {}
    except Exception:
        # Unreadable / corrupt file: do not blind-overwrite whatever is
        # there with a partial rewrite built from a JSON parse we couldn't
        # even do -- same "never destroy user config" caution as load().
        return False

    data.update(patch)

    temporary = None
    try:
        refuse_isolated_owner_path(path)
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory or ".",
                                         prefix=".config-", delete=False) as f:
            temporary = f.name
            json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
        temporary = None
        return True
    except OSError:
        return False
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass
