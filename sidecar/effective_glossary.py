"""Fail-closed evidence primitives for directional safety terminology.

This module exports protected/domain/pass-through behavior as the strict
Phase-0 directional snapshot.  The closed inventory additionally binds every
file that can affect terminology, but dictionary corrections and vocabulary
rewrites are deliberately *not* represented as directional glossary entries.
Consequently this is an exporter/attestation primitive, not proof that a live
``TerminologyEngine`` consumed the inventoried bytes.  Product integration
must make the engine consume one captured byte bundle before release tooling
may treat the attestation as runtime-load evidence.  Attestations contain
hashes and identities only; they never contain terms or meeting content.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import enterprise_policy
from platform_paths import refuse_isolated_owner_glossary


SNAPSHOT_ARTIFACT_TYPE = "malbit.phase0.glossary-snapshot.v1"
ATTESTATION_ARTIFACT_TYPE = "malbit.runtime.effective-glossary-attestation.v1"
MAX_SOURCE_BYTES = 8 * 1024 * 1024
MAX_ENTRIES = 10_000
MAX_SURFACES_PER_SIDE = 128
MAX_ALIASES_PER_DIRECTION = 256
MAX_TOTAL_SURFACES = 8_192
MAX_TOTAL_CODEPOINTS = 2_000_000
_SHA256 = __import__("re").compile(r"^[0-9a-f]{64}$")
_TERM_ID = __import__("re").compile(r"^[a-z0-9][a-z0-9._-]{0,95}$")
_ATTESTATION_KEYS = {
    "schema_version",
    "artifact_type",
    "engine_instance_id",
    "load_event_id",
    "session_id",
    "build_identity",
    "config_identity",
    "reload_sequence",
    "effective_snapshot_sha256",
    "entries_sha256",
    "source_inventory_sha256",
    "managed_authority_sha256",
    "transformation_rules_sha256",
    "attestation_sha256",
}

_SOURCE_SPECS = (
    ("base_manifest", "base", "base-glossary-manifest.v1.json", True),
    ("base_protected_terms", "base", "protected_terms.json", True),
    ("base_domain_glossary", "base", "domain_glossary.json", True),
    ("base_user_dictionary", "base", "user_dictionary.json", True),
    ("base_user_vocabulary", "base", "user_vocabulary.json", True),
    ("base_source_side_policy", "base", "source_side_ko_only.json", True),
    ("local_protected_terms", "override", "protected_terms.local.json", False),
    ("local_domain_glossary", "override", "domain_glossary.local.json", False),
    ("local_source_side_glossary", "override", "source_side_ko_only.local.json", False),
    ("local_confirmed_rewrites", "override", "learned_rewrites.json", False),
    ("local_legacy_dictionary", "override", "user_dictionary.local.json", False),
    ("local_user_vocabulary", "override", "user_vocabulary.local.json", False),
    ("managed_envelope", "override", "managed-override.v1.json", False),
    ("managed_signature", "override", "managed-override.v1.sig", False),
)
_TRANSFORMATION_RULES = (
    "scope-protected-domain-and-source-side-policy-only",
    "dictionary-vocabulary-and-confirmed-rewrites-inventory-bound-not-directional",
    "nfc-strip-surfaces",
    "protected-pass-through-both-directions",
    "protected-precedes-domain-casefold",
    "source-side-ko-only-suppresses-en-ko",
    "domain-pairs-expand-directionally",
    "same-target-sources-grouped",
    "canonical-json-sorted",
)


class EffectiveGlossaryError(RuntimeError):
    """The effective glossary cannot be represented or attested exactly."""


@dataclass(frozen=True)
class CapturedGlossaryBundle:
    """Immutable source bytes and their descriptor-bound closed inventory."""

    inventory: tuple[dict[str, object], ...]
    sources: Mapping[str, bytes | None]

    def source(self, role: str) -> bytes | None:
        if role not in self.sources:
            raise EffectiveGlossaryError(f"unknown effective glossary source: {role}")
        return self.sources[role]


def canonical_json_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise EffectiveGlossaryError("effective glossary is not canonical JSON") from error


def phase0_json_bytes(value: object) -> bytes:
    """Exact newline-terminated canonical encoding required by Phase-0."""
    return canonical_json_bytes(value) + b"\n"


def _open_directory(path: Path) -> tuple[int, os.stat_result]:
    try:
        before = path.stat(follow_symlinks=False)
    except FileNotFoundError as error:
        raise EffectiveGlossaryError(
            f"effective glossary source directory is missing: {path}"
        ) from error
    if not stat.S_ISDIR(before.st_mode) or stat.S_ISLNK(before.st_mode):
        raise EffectiveGlossaryError("effective glossary source parent is invalid")
    descriptor = os.open(
        path,
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0),
    )
    try:
        opened = os.fstat(descriptor)
        if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise EffectiveGlossaryError(
                "effective glossary source parent changed while opening"
            )
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor, opened


def _capture_source_at(
    directory_descriptor: int,
    filename: str,
    *,
    required: bool,
) -> tuple[bool, bytes | None, str | None, tuple[int, int, int, int, int] | None]:
    try:
        before = os.stat(
            filename, dir_fd=directory_descriptor, follow_symlinks=False
        )
    except FileNotFoundError:
        if required:
            raise EffectiveGlossaryError(
                f"required effective glossary source is missing: {filename}"
            )
        return False, None, None, None
    if (
        not stat.S_ISREG(before.st_mode)
        or stat.S_ISLNK(before.st_mode)
        or before.st_nlink != 1
        or before.st_size > MAX_SOURCE_BYTES
    ):
        raise EffectiveGlossaryError(
            f"effective glossary source is not a bounded private file: {filename}"
        )
    descriptor = os.open(
        filename,
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0),
        dir_fd=directory_descriptor,
    )
    try:
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_nlink != 1
            or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
            or opened.st_size != before.st_size
        ):
            raise EffectiveGlossaryError(
                f"effective glossary source changed while opening: {filename}"
            )
        try:
            with os.fdopen(descriptor, "rb", closefd=False) as source:
                refuse_isolated_owner_glossary(source)
        except (OSError, ValueError) as error:
            raise EffectiveGlossaryError(
                "owner glossary is unavailable in isolated development"
            ) from error
        chunks: list[bytes] = []
        offset = 0
        while offset < opened.st_size:
            chunk = os.pread(descriptor, min(64 * 1024, opened.st_size - offset), offset)
            if not chunk:
                raise EffectiveGlossaryError(
                    f"effective glossary source is incomplete: {filename}"
                )
            chunks.append(chunk)
            offset += len(chunk)
        after = os.stat(
            filename, dir_fd=directory_descriptor, follow_symlinks=False
        )
        if (
            (after.st_dev, after.st_ino) != (opened.st_dev, opened.st_ino)
            or after.st_size != opened.st_size
            or after.st_mtime_ns != opened.st_mtime_ns
            or after.st_ctime_ns != opened.st_ctime_ns
        ):
            raise EffectiveGlossaryError(
                f"effective glossary source changed while reading: {filename}"
            )
    finally:
        os.close(descriptor)
    body = b"".join(chunks)
    identity = (
        opened.st_dev, opened.st_ino, opened.st_size,
        opened.st_mtime_ns, opened.st_ctime_ns,
    )
    return True, body, hashlib.sha256(body).hexdigest(), identity


def _read_source_at(
    directory_descriptor: int,
    filename: str,
    *,
    required: bool,
) -> tuple[bool, int, str | None]:
    present, body, digest, _identity = _capture_source_at(
        directory_descriptor, filename, required=required
    )
    return present, len(body) if body is not None else 0, digest


def _revalidate_source_at(
    directory_descriptor: int,
    filename: str,
    identity: tuple[int, int, int, int, int] | None,
) -> None:
    try:
        current = os.stat(
            filename, dir_fd=directory_descriptor, follow_symlinks=False
        )
    except FileNotFoundError:
        if identity is None:
            return
        raise EffectiveGlossaryError(
            f"effective glossary source changed after capture: {filename}"
        )
    if identity is None or (
        current.st_dev, current.st_ino, current.st_size,
        current.st_mtime_ns, current.st_ctime_ns,
    ) != identity:
        raise EffectiveGlossaryError(
            f"effective glossary source changed after capture: {filename}"
        )


def _assert_directory_path(path: Path, opened: os.stat_result) -> None:
    try:
        current = path.stat(follow_symlinks=False)
    except FileNotFoundError as error:
        raise EffectiveGlossaryError(
            "effective glossary source parent path was replaced"
        ) from error
    if (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
        raise EffectiveGlossaryError(
            "effective glossary source parent path was replaced"
        )


def _assert_path_absent(path: Path) -> None:
    """Require an optional path to remain absent without following symlinks."""
    try:
        path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return
    raise EffectiveGlossaryError(
        "optional effective glossary source directory appeared during capture"
    )


def capture_source_bundle(
    base_directory: Path,
    override_directory: Path,
    *,
    managed_policy_path: Path | None = None,
    allow_missing_required: bool = False,
) -> CapturedGlossaryBundle:
    if os.name == "nt":
        from effective_glossary_windows import capture_sources, WindowsGlossaryError
        try:
            inventory, sources = capture_sources(
                base_directory, override_directory,
                managed_policy_path or enterprise_policy.policy_path(),
                _SOURCE_SPECS, MAX_SOURCE_BYTES, allow_missing_required,
            )
        except WindowsGlossaryError as error:
            raise EffectiveGlossaryError(str(error)) from error
        return CapturedGlossaryBundle(inventory, MappingProxyType(sources))
    roots = {"base": Path(base_directory), "override": Path(override_directory)}
    opened_roots: dict[str, tuple[int, os.stat_result]] = {}
    absent_roots: set[str] = set()
    try:
        opened_roots["base"] = _open_directory(roots["base"])
        try:
            opened_roots["override"] = _open_directory(roots["override"])
        except EffectiveGlossaryError:
            # The private override tree is optional.  A missing tree means the
            # same thing as every optional candidate being absent; an existing
            # symlink/non-directory/failed open remains a hard failure.
            try:
                roots["override"].stat(follow_symlinks=False)
            except FileNotFoundError:
                absent_roots.add("override")
            else:
                raise
    except BaseException:
        for descriptor, _opened in opened_roots.values():
            os.close(descriptor)
        raise
    records: list[dict[str, object]] = []
    sources: dict[str, bytes | None] = {}
    captured_identities: list[tuple[str, str, tuple[int, int, int, int, int] | None]] = []
    try:
        for role, scope, filename, required in _SOURCE_SPECS:
            if scope in absent_roots:
                if required and not allow_missing_required:
                    raise EffectiveGlossaryError(
                        f"required effective glossary source is missing: {filename}"
                    )
                present, body, digest, identity = False, None, None, None
            else:
                present, body, digest, identity = _capture_source_at(
                    opened_roots[scope][0], filename,
                    required=required and not allow_missing_required,
                )
            sources[role] = body
            if scope not in absent_roots:
                captured_identities.append((scope, filename, identity))
            records.append(
                {
                    "role": role,
                    "scope": scope,
                    "filename": filename,
                    "path": os.path.abspath(roots[scope] / filename),
                    "required": required,
                    "present": present,
                    "bytes": len(body) if body is not None else 0,
                    "sha256": digest,
                }
            )
        policy_path = Path(managed_policy_path or enterprise_policy.policy_path())
        policy_parent = policy_path.parent
        policy_parent_absent = False
        try:
            policy_descriptor, policy_opened = _open_directory(policy_parent)
        except EffectiveGlossaryError:
            try:
                policy_parent.stat(follow_symlinks=False)
            except FileNotFoundError:
                policy_parent_absent = True
            else:
                raise
            present, body, digest, policy_identity = False, None, None, None
        else:
            try:
                present, body, digest, policy_identity = _capture_source_at(
                    policy_descriptor, policy_path.name, required=False
                )
                _assert_directory_path(policy_parent, policy_opened)
                _revalidate_source_at(
                    policy_descriptor, policy_path.name, policy_identity
                )
            finally:
                os.close(policy_descriptor)
        records.append(
            {
                "role": "managed_trust_policy",
                "scope": "administrator",
                "filename": policy_path.name,
                "path": os.path.abspath(policy_path),
                "required": False,
                "present": present,
                "bytes": len(body) if body is not None else 0,
                "sha256": digest,
            }
        )
        sources["managed_trust_policy"] = body
        for scope, filename, identity in captured_identities:
            _revalidate_source_at(opened_roots[scope][0], filename, identity)
        for scope, path in roots.items():
            if scope in absent_roots:
                _assert_path_absent(path)
            else:
                _assert_directory_path(path, opened_roots[scope][1])
        if policy_parent_absent:
            _assert_path_absent(policy_parent)
        inventory = tuple(records)
        return CapturedGlossaryBundle(
            inventory=inventory,
            sources=MappingProxyType(dict(sources)),
        )
    finally:
        for descriptor, _opened in opened_roots.values():
            os.close(descriptor)


def capture_source_inventory(
    base_directory: Path,
    override_directory: Path,
    *,
    managed_policy_path: Path | None = None,
) -> tuple[dict[str, object], ...]:
    return capture_source_bundle(
        base_directory,
        override_directory,
        managed_policy_path=managed_policy_path,
    ).inventory


def inventory_sha256(inventory: tuple[dict[str, object], ...]) -> str:
    return hashlib.sha256(canonical_json_bytes(list(inventory))).hexdigest()


def _validate_inventory(inventory: tuple[dict[str, object], ...]) -> None:
    expected = [
        (role, scope, filename, required)
        for role, scope, filename, required in _SOURCE_SPECS
    ] + [("managed_trust_policy", "administrator", None, False)]
    if not isinstance(inventory, tuple) or len(inventory) != len(expected):
        raise EffectiveGlossaryError("effective glossary source inventory is incomplete")
    for row, (role, scope, filename, required) in zip(inventory, expected):
        if not isinstance(row, dict) or set(row) != {
            "role", "scope", "filename", "path", "required", "present",
            "bytes", "sha256",
        }:
            raise EffectiveGlossaryError("effective glossary inventory row is invalid")
        present = row.get("present")
        size = row.get("bytes")
        digest = row.get("sha256")
        if (
            row.get("role") != role
            or row.get("scope") != scope
            or (filename is not None and row.get("filename") != filename)
            or row.get("required") is not required
            or type(present) is not bool
            or type(size) is not int
            or not 0 <= size <= MAX_SOURCE_BYTES
            or not isinstance(row.get("path"), str)
            or not os.path.isabs(row["path"])
            or not isinstance(row.get("filename"), str)
            or not row["filename"]
        ):
            raise EffectiveGlossaryError("effective glossary inventory row is invalid")
        if present:
            if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
                raise EffectiveGlossaryError("effective glossary inventory digest is invalid")
        elif size != 0 or digest is not None or required:
            raise EffectiveGlossaryError("effective glossary inventory absence is invalid")


def _surface(value: object) -> str:
    if not isinstance(value, str):
        raise EffectiveGlossaryError("effective glossary surface is not text")
    result = unicodedata.normalize("NFC", value).strip()
    if not result or len(result) > 1024:
        raise EffectiveGlossaryError("effective glossary surface is invalid")
    if result != value:
        # The live matcher consumes exact strings.  Normalizing only in the
        # exporter would attest semantics that the running engine does not use.
        raise EffectiveGlossaryError(
            "effective glossary surface is not runtime-canonical"
        )
    return value


def _phase0_surface(value: str) -> str:
    """The producer/verifier's exact opportunity identity normalization."""
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def _is_upper_abbreviation(value: str) -> bool:
    # Keep this deliberately identical to terminology._is_upper_abbrev.  The
    # exporter must reject semantics Phase-0 cannot express rather than
    # silently treating a case-sensitive runtime abbreviation as casefolded.
    return any(char.isupper() for char in value) and not any(
        char.islower() for char in value
    )


def _validate_snapshot(snapshot: Mapping[str, object]) -> None:
    if set(snapshot) != {
        "schema_version", "artifact_type", "entries_sha256", "entries"
    }:
        raise EffectiveGlossaryError("effective glossary snapshot shape is invalid")
    entries = snapshot.get("entries")
    if (
        type(snapshot.get("schema_version")) is not int
        or snapshot.get("schema_version") != 1
        or snapshot.get("artifact_type") != SNAPSHOT_ARTIFACT_TYPE
        or not isinstance(entries, list)
        or not entries
        or len(entries) > MAX_ENTRIES
        or snapshot.get("entries_sha256")
        != hashlib.sha256(phase0_json_bytes(entries)).hexdigest()
    ):
        raise EffectiveGlossaryError("effective glossary snapshot metadata is invalid")

    term_ids: list[str] = []
    populated_directions: set[str] = set()
    seen_sources = {"en-ko": set(), "ko-en": set()}
    seen_targets = {"en-ko": set(), "ko-en": set()}
    total_surfaces = 0
    total_codepoints = 0
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != {"term_id", "directions"}:
            raise EffectiveGlossaryError(
                f"effective glossary entry {index} is malformed"
            )
        term_id = entry.get("term_id")
        directions = entry.get("directions")
        if (
            not isinstance(term_id, str)
            or _TERM_ID.fullmatch(term_id) is None
            or not isinstance(directions, dict)
            or not directions
            or not set(directions) <= {"en-ko", "ko-en"}
        ):
            raise EffectiveGlossaryError(
                f"effective glossary entry {index} is invalid"
            )
        term_ids.append(term_id)
        for direction, sides in directions.items():
            populated_directions.add(direction)
            if (
                not isinstance(sides, dict)
                or set(sides) not in (
                    {"source_surfaces", "target_surfaces"},
                    {"source_surfaces", "target_surfaces", "casefold_aliases"},
                )
            ):
                raise EffectiveGlossaryError(
                    f"effective glossary direction {term_id}:{direction} is malformed"
                )
            classes: dict[str, dict[str, list[str]]] = {}
            for side in ("source_surfaces", "target_surfaces"):
                values = sides.get(side)
                if (
                    not isinstance(values, list)
                    or not 1 <= len(values) <= MAX_SURFACES_PER_SIDE
                    or values != sorted(set(values))
                ):
                    raise EffectiveGlossaryError(
                        f"effective glossary {term_id}:{direction}:{side} is invalid"
                    )
                grouped: dict[str, list[str]] = {}
                for value in values:
                    canonical = _surface(value)
                    grouped.setdefault(_phase0_surface(canonical), []).append(canonical)
                classes[side] = grouped
                total_surfaces += len(values)
                total_codepoints += sum(len(value) for value in values)

            aliases = sides.get("casefold_aliases", [])
            if (
                not isinstance(aliases, list)
                or len(aliases) > MAX_ALIASES_PER_DIRECTION
                or ("casefold_aliases" in sides and not aliases)
            ):
                raise EffectiveGlossaryError(
                    f"effective glossary {term_id}:{direction}:casefold aliases are invalid"
                )
            declared: dict[tuple[str, str], tuple[str, ...]] = {}
            order: list[tuple[str, str]] = []
            for alias in aliases:
                if not isinstance(alias, dict) or set(alias) != {
                    "side", "normalized_surface", "surfaces"
                }:
                    raise EffectiveGlossaryError(
                        f"effective glossary {term_id}:{direction}:casefold alias is malformed"
                    )
                alias_side = alias.get("side")
                normalized = alias.get("normalized_surface")
                raw_surfaces = alias.get("surfaces")
                if (
                    alias_side not in {"source", "target"}
                    or not isinstance(normalized, str)
                    or not normalized
                    or len(normalized) > 1024
                    or normalized != _phase0_surface(normalized)
                    or not isinstance(raw_surfaces, list)
                    or not 2 <= len(raw_surfaces) <= MAX_SURFACES_PER_SIDE
                    or raw_surfaces != sorted(set(raw_surfaces))
                ):
                    raise EffectiveGlossaryError(
                        f"effective glossary {term_id}:{direction}:casefold alias is invalid"
                    )
                for value in raw_surfaces:
                    if _phase0_surface(_surface(value)) != normalized:
                        raise EffectiveGlossaryError(
                            f"effective glossary {term_id}:{direction}:casefold alias is invalid"
                        )
                key = (alias_side, normalized)
                side_key = f"{alias_side}_surfaces"
                if (
                    key in declared
                    or classes[side_key].get(normalized) != raw_surfaces
                ):
                    raise EffectiveGlossaryError(
                        f"effective glossary {term_id}:{direction}:casefold alias is invalid"
                    )
                declared[key] = tuple(raw_surfaces)
                order.append(key)
            expected = {
                (
                    "source" if side == "source_surfaces" else "target",
                    normalized,
                )
                for side, grouped in classes.items()
                for normalized, raw_surfaces in grouped.items()
                if len(raw_surfaces) > 1
            }
            if set(declared) != expected or order != sorted(order):
                raise EffectiveGlossaryError(
                    f"effective glossary {term_id}:{direction}:casefold aliases are incomplete"
                )

            normalized_sources = set(classes["source_surfaces"])
            normalized_targets = set(classes["target_surfaces"])
            if (
                seen_sources[direction] & normalized_sources
                or seen_targets[direction] & normalized_targets
            ):
                raise EffectiveGlossaryError(
                    "effective glossary aliases are ambiguous under Phase-0 normalization"
                )
            seen_sources[direction].update(normalized_sources)
            seen_targets[direction].update(normalized_targets)

    if term_ids != sorted(set(term_ids)):
        raise EffectiveGlossaryError(
            "effective glossary term IDs are not unique and sorted"
        )
    if populated_directions != {"en-ko", "ko-en"}:
        raise EffectiveGlossaryError(
            "effective glossary must populate both directions"
        )
    if (
        total_surfaces > MAX_TOTAL_SURFACES
        or total_codepoints > MAX_TOTAL_CODEPOINTS
    ):
        raise EffectiveGlossaryError(
            "effective glossary exceeds the complexity limit"
        )


def _assemble_directional_snapshot(
    protected_terms: object,
    domain_glossary: object,
    source_side_ko_only: object,
) -> dict[str, object]:
    """Export only protected/domain/pass-through directional semantics."""
    if not isinstance(protected_terms, (tuple, list)):
        raise EffectiveGlossaryError("effective protected terms are invalid")
    if not isinstance(domain_glossary, (dict, tuple, list)):
        raise EffectiveGlossaryError("effective domain glossary is invalid")
    terms = sorted({_surface(term) for term in protected_terms})
    protected_by_phase0: dict[str, set[str]] = {}
    for term in terms:
        identity = _phase0_surface(term)
        protected_by_phase0.setdefault(identity, set()).add(term)
    protected_keys = set(protected_by_phase0)
    if not isinstance(source_side_ko_only, (set, frozenset, tuple, list)):
        raise EffectiveGlossaryError("effective source-side policy is invalid")
    ko_only = {_surface(term).casefold() for term in source_side_ko_only}
    pairs = (
        list(domain_glossary.items())
        if isinstance(domain_glossary, dict)
        else list(domain_glossary)
    )

    # Group by direction and effective target. This matches the release
    # contract's one-to-one source ownership while preserving synonyms that
    # intentionally resolve to one canonical target.
    grouped: dict[tuple[str, str], dict[str, set[str]]] = {}

    def add_edge(direction: str, source: str, target: str) -> None:
        group = grouped.setdefault(
            (direction, _phase0_surface(target)),
            {"sources": set(), "targets": set()},
        )
        group["sources"].add(source)
        group["targets"].add(target)

    def protected_matches(identity: str, surface: str) -> bool:
        return any(
            protected == surface
            if _is_upper_abbreviation(protected)
            else protected.casefold() == surface.casefold()
            for protected in protected_by_phase0[identity]
        )

    for term in terms:
        for direction in ("en-ko", "ko-en"):
            add_edge(direction, term, term)
    for item in pairs:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise EffectiveGlossaryError("effective domain glossary row is invalid")
        english, korean = _surface(item[0]), _surface(item[1])
        english_key = _phase0_surface(english)
        korean_key = _phase0_surface(korean)
        # Runtime protected placeholders run first and therefore shadow a
        # domain source with the same case-insensitive surface. Uppercase-only
        # abbreviations are case-sensitive at runtime, which the Phase-0
        # casefolded opportunity contract cannot represent faithfully.
        if english_key in protected_keys:
            if not protected_matches(english_key, english):
                raise EffectiveGlossaryError(
                    "runtime case-sensitive protected/domain collision is not representable"
                )
        if english_key not in protected_keys and english.casefold() not in ko_only:
            add_edge("en-ko", english, korean)
        if korean_key in protected_keys:
            if not protected_matches(korean_key, korean):
                raise EffectiveGlossaryError(
                    "runtime case-sensitive protected/domain collision is not representable"
                )
        if korean_key not in protected_keys:
            add_edge("ko-en", korean, english)

    entries: list[dict[str, object]] = []
    for (direction, _target_identity), group in sorted(grouped.items()):
        sources = sorted(group["sources"])
        targets = sorted(group["targets"])
        aliases: list[dict[str, object]] = []
        for side, surfaces in (("source", sources), ("target", targets)):
            by_identity: dict[str, list[str]] = {}
            for surface in surfaces:
                by_identity.setdefault(_phase0_surface(surface), []).append(surface)
            aliases.extend(
                {
                    "side": side,
                    "normalized_surface": normalized,
                    "surfaces": values,
                }
                for normalized, values in sorted(by_identity.items())
                if len(values) > 1
            )
        aliases.sort(key=lambda row: (row["side"], row["normalized_surface"]))
        sides: dict[str, object] = {
            "source_surfaces": sources,
            "target_surfaces": targets,
        }
        if aliases:
            sides["casefold_aliases"] = aliases
        # Preserve the established identifier for the collision-free v1 form.
        # The optional alias field is semantically empty when absent, so this
        # is the only backward-compatible identity reuse that is safe.
        identity_payload: object = (
            [direction, targets[0], sources]
            if not aliases and len(targets) == 1
            else [direction, sides]
        )
        identity = hashlib.sha256(
            canonical_json_bytes(identity_payload)
        ).hexdigest()[:24]
        entries.append(
            {
                "term_id": f"effective.{direction}.{identity}",
                "directions": {direction: sides},
            }
        )
    entries.sort(key=lambda row: row["term_id"])
    if not 1 <= len(entries) <= MAX_ENTRIES:
        raise EffectiveGlossaryError("effective glossary entry count is invalid")
    return {
        "schema_version": 1,
        "artifact_type": SNAPSHOT_ARTIFACT_TYPE,
        "entries_sha256": hashlib.sha256(phase0_json_bytes(entries)).hexdigest(),
        "entries": entries,
    }


def build_directional_snapshot(
    protected_terms: object,
    domain_glossary: object,
    source_side_ko_only: object,
) -> dict[str, object]:
    snapshot = _assemble_directional_snapshot(
        protected_terms, domain_glossary, source_side_ko_only
    )
    _validate_snapshot(snapshot)
    return snapshot


def build_directional_load_evidence(
    protected_terms: object,
    domain_glossary: object,
    source_side_ko_only: object,
    inventory: tuple[dict[str, object], ...],
    *,
    managed_authority: Mapping[str, object] | None,
) -> dict[str, object]:
    snapshot = _assemble_directional_snapshot(
        protected_terms, domain_glossary, source_side_ko_only
    )
    return build_load_evidence(snapshot, inventory, managed_authority=managed_authority)


def build_load_evidence(
    snapshot: Mapping[str, object],
    inventory: tuple[dict[str, object], ...],
    *,
    managed_authority: Mapping[str, object] | None,
) -> dict[str, object]:
    _validate_snapshot(snapshot)
    _validate_inventory(inventory)
    managed = None
    if managed_authority is not None:
        managed = {
            "authority_id": managed_authority.get("authority_id"),
            "key_id": managed_authority.get("key_id"),
            "revision": managed_authority.get("revision"),
        }
        if (
            not isinstance(managed["authority_id"], str)
            or not managed["authority_id"]
            or not isinstance(managed["key_id"], str)
            or not managed["key_id"]
            or type(managed["revision"]) is not int
            or managed["revision"] < 0
        ):
            raise EffectiveGlossaryError("managed glossary authority is invalid")
        by_role = {row["role"]: row for row in inventory}
        if not all(
            by_role[role]["present"]
            for role in (
                "managed_envelope", "managed_signature", "managed_trust_policy"
            )
        ):
            raise EffectiveGlossaryError(
                "managed glossary authority lacks a complete captured trust chain"
            )
    return {
        "snapshot": dict(snapshot),
        "snapshot_sha256": hashlib.sha256(phase0_json_bytes(snapshot)).hexdigest(),
        "source_inventory": [dict(row) for row in inventory],
        "source_inventory_sha256": inventory_sha256(inventory),
        "managed_authority": managed,
        "transformation_rules": list(_TRANSFORMATION_RULES),
    }


def build_runtime_attestation(
    evidence: Mapping[str, object],
    *,
    engine_instance_id: str,
    load_event_id: str,
    reload_sequence: int,
    session_id: str,
    build_identity: str,
    config_identity: str,
) -> dict[str, object]:
    if set(evidence) != {
        "snapshot", "snapshot_sha256", "source_inventory",
        "source_inventory_sha256", "managed_authority", "transformation_rules",
    }:
        raise EffectiveGlossaryError("runtime glossary load evidence shape is invalid")
    identities = {
        "engine_instance_id": engine_instance_id,
        "load_event_id": load_event_id,
        "session_id": session_id,
        "build_identity": build_identity,
        "config_identity": config_identity,
    }
    if any(not isinstance(value, str) or not value for value in identities.values()):
        raise EffectiveGlossaryError("runtime glossary attestation identity is missing")
    try:
        uuid.UUID(engine_instance_id)
        uuid.UUID(load_event_id)
    except (ValueError, AttributeError) as error:
        raise EffectiveGlossaryError("runtime glossary load identity is invalid") from error
    if type(reload_sequence) is not int or reload_sequence < 1:
        raise EffectiveGlossaryError("runtime glossary reload sequence is invalid")
    snapshot = evidence.get("snapshot")
    if not isinstance(snapshot, Mapping):
        raise EffectiveGlossaryError("runtime glossary snapshot is missing")
    _validate_snapshot(snapshot)
    snapshot_sha256 = hashlib.sha256(phase0_json_bytes(snapshot)).hexdigest()
    if evidence.get("snapshot_sha256") != snapshot_sha256:
        raise EffectiveGlossaryError("runtime glossary snapshot evidence is inconsistent")
    raw_inventory = evidence.get("source_inventory")
    if not isinstance(raw_inventory, list) or any(
        not isinstance(row, dict) for row in raw_inventory
    ):
        raise EffectiveGlossaryError("runtime glossary source inventory is invalid")
    inventory = tuple(dict(row) for row in raw_inventory)
    _validate_inventory(inventory)
    if evidence.get("source_inventory_sha256") != inventory_sha256(inventory):
        raise EffectiveGlossaryError("runtime glossary inventory evidence is inconsistent")
    if evidence.get("transformation_rules") != list(_TRANSFORMATION_RULES):
        raise EffectiveGlossaryError("runtime glossary transformation evidence is invalid")
    artifact = {
        "schema_version": 1,
        "artifact_type": ATTESTATION_ARTIFACT_TYPE,
        **identities,
        "reload_sequence": reload_sequence,
        "effective_snapshot_sha256": snapshot_sha256,
        "entries_sha256": snapshot.get("entries_sha256") if isinstance(snapshot, dict) else None,
        "source_inventory_sha256": evidence.get("source_inventory_sha256"),
        # Authority labels may identify a customer or tenant. Bind them without
        # copying that metadata into the otherwise content-free runtime file.
        "managed_authority_sha256": hashlib.sha256(
            canonical_json_bytes(evidence.get("managed_authority"))
        ).hexdigest(),
        "transformation_rules_sha256": hashlib.sha256(
            canonical_json_bytes(evidence.get("transformation_rules"))
        ).hexdigest(),
    }
    for key in (
        "effective_snapshot_sha256",
        "entries_sha256",
        "source_inventory_sha256",
        "managed_authority_sha256",
        "transformation_rules_sha256",
    ):
        if not isinstance(artifact[key], str) or _SHA256.fullmatch(artifact[key]) is None:
            raise EffectiveGlossaryError("runtime glossary attestation digest is invalid")
    artifact["attestation_sha256"] = hashlib.sha256(
        canonical_json_bytes(artifact)
    ).hexdigest()
    return artifact


def write_runtime_attestation(path: Path, artifact: Mapping[str, object]) -> None:
    """Durably publish a new attestation under an already-provisioned parent.

    Publication is anchored to an opened directory descriptor, refuses parent
    symlinks/path replacement, and uses a hard-link publish step so an existing
    attestation is never overwritten.
    """
    if os.name == "nt":
        raise EffectiveGlossaryError("Windows runtime attestation publication is unavailable")
    payload = canonical_json_bytes(artifact)
    directory = Path(path).parent
    filename = Path(path).name
    if filename in {"", ".", ".."}:
        raise EffectiveGlossaryError("runtime attestation filename is invalid")
    try:
        before = directory.stat(follow_symlinks=False)
    except FileNotFoundError as error:
        raise EffectiveGlossaryError(
            "runtime attestation parent must already exist"
        ) from error
    if (
        not stat.S_ISDIR(before.st_mode)
        or stat.S_ISLNK(before.st_mode)
        or before.st_mode & 0o022
        or before.st_uid != os.geteuid()
    ):
        raise EffectiveGlossaryError(
            "runtime attestation parent is not a private directory"
        )
    directory_descriptor = os.open(
        directory,
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0),
    )
    opened = os.fstat(directory_descriptor)
    if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
        os.close(directory_descriptor)
        raise EffectiveGlossaryError("runtime attestation parent changed while opening")
    temporary = f".{filename}.{uuid.uuid4().hex}.tmp"
    descriptor = -1
    published_identity: tuple[int, int] | None = None
    publication_complete = False
    try:
        descriptor = os.open(
            temporary,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0),
            0o600,
            dir_fd=directory_descriptor,
        )
        os.fchmod(descriptor, 0o600)
        view = memoryview(payload)
        offset = 0
        while offset < len(view):
            written = os.write(descriptor, view[offset:])
            if written <= 0:
                raise OSError("runtime glossary attestation write stalled")
            offset += written
        os.fsync(descriptor)
        staged_stat = os.fstat(descriptor)
        published_identity = (staged_stat.st_dev, staged_stat.st_ino)
        # Keep the inode live through rollback even if both names are removed.
        # Otherwise a replacement can reuse its device/inode pair.
        try:
            os.link(
                temporary,
                filename,
                src_dir_fd=directory_descriptor,
                dst_dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
        except FileExistsError as error:
            raise EffectiveGlossaryError(
                "runtime attestation destination already exists"
            ) from error
        os.unlink(temporary, dir_fd=directory_descriptor)
        published_stat = os.stat(
            filename, dir_fd=directory_descriptor, follow_symlinks=False
        )
        if (
            (published_stat.st_dev, published_stat.st_ino) != published_identity
            or not stat.S_ISREG(published_stat.st_mode)
            or stat.S_IMODE(published_stat.st_mode) != 0o600
            or published_stat.st_uid != os.geteuid()
            or published_stat.st_nlink != 1
        ):
            raise EffectiveGlossaryError(
                "runtime attestation publication is not a private file"
            )
        check_descriptor = os.open(
            filename,
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=directory_descriptor,
        )
        try:
            checked = os.fstat(check_descriptor)
            if (
                (checked.st_dev, checked.st_ino)
                != (published_stat.st_dev, published_stat.st_ino)
                or checked.st_size != len(payload)
                or checked.st_nlink != 1
            ):
                raise EffectiveGlossaryError(
                    "runtime attestation publication identity changed"
                )
            if os.read(check_descriptor, len(payload) + 1) != payload:
                raise EffectiveGlossaryError(
                    "runtime attestation publication verification failed"
                )
        finally:
            os.close(check_descriptor)
        after = directory.stat(follow_symlinks=False)
        if (after.st_dev, after.st_ino) != (opened.st_dev, opened.st_ino):
            raise EffectiveGlossaryError("runtime attestation parent path was replaced")
        os.fsync(directory_descriptor)
        publication_complete = True
    finally:
        try:
            try:
                os.unlink(temporary, dir_fd=directory_descriptor)
            except OSError:
                pass
            if published_identity is not None and not publication_complete:
                # A caller must never observe a raised publication attempt as a
                # successful attestation. Roll back only the inode this invocation
                # linked; a same-name replacement is somebody else's file.
                try:
                    current = os.stat(
                        filename,
                        dir_fd=directory_descriptor,
                        follow_symlinks=False,
                    )
                    if (current.st_dev, current.st_ino) == published_identity:
                        os.unlink(filename, dir_fd=directory_descriptor)
                        try:
                            os.fsync(directory_descriptor)
                        except OSError:
                            pass
                except OSError:
                    pass
        finally:
            try:
                if descriptor >= 0:
                    os.close(descriptor)
            finally:
                os.close(directory_descriptor)


def verify_runtime_attestation(
    snapshot: Mapping[str, object],
    attestation: Mapping[str, object],
    *,
    session_id: str,
    build_identity: str,
    config_identity: str,
    engine_instance_id: str,
    load_event_id: str,
    reload_sequence: int,
    source_inventory_sha256: str,
    managed_authority_sha256: str,
    transformation_rules_sha256: str,
) -> None:
    if set(attestation) != _ATTESTATION_KEYS:
        raise EffectiveGlossaryError("runtime glossary attestation shape is invalid")
    if (
        type(attestation.get("schema_version")) is not int
        or attestation.get("schema_version") != 1
    ):
        raise EffectiveGlossaryError("runtime glossary attestation version is invalid")
    if attestation.get("artifact_type") != ATTESTATION_ARTIFACT_TYPE:
        raise EffectiveGlossaryError("runtime glossary attestation type is invalid")
    _validate_snapshot(snapshot)
    try:
        uuid.UUID(engine_instance_id)
        uuid.UUID(load_event_id)
    except (ValueError, AttributeError) as error:
        raise EffectiveGlossaryError("runtime glossary load identity is invalid") from error
    if type(reload_sequence) is not int or reload_sequence < 1:
        raise EffectiveGlossaryError("runtime glossary reload sequence is invalid")
    for field in (
        "effective_snapshot_sha256",
        "entries_sha256",
        "source_inventory_sha256",
        "managed_authority_sha256",
        "transformation_rules_sha256",
        "attestation_sha256",
    ):
        value = attestation.get(field)
        if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
            raise EffectiveGlossaryError("runtime glossary attestation digest is invalid")
    if attestation.get("session_id") != session_id:
        raise EffectiveGlossaryError("runtime glossary attestation session is stale")
    if attestation.get("build_identity") != build_identity:
        raise EffectiveGlossaryError("runtime glossary attestation build is stale")
    if attestation.get("config_identity") != config_identity:
        raise EffectiveGlossaryError("runtime glossary attestation config is stale")
    if attestation.get("engine_instance_id") != engine_instance_id:
        raise EffectiveGlossaryError("runtime glossary attestation engine is stale")
    if attestation.get("load_event_id") != load_event_id:
        raise EffectiveGlossaryError("runtime glossary attestation load event is stale")
    if attestation.get("reload_sequence") != reload_sequence:
        raise EffectiveGlossaryError("runtime glossary attestation reload is stale")
    if attestation.get("source_inventory_sha256") != source_inventory_sha256:
        raise EffectiveGlossaryError("runtime glossary attestation inventory is stale")
    if attestation.get("managed_authority_sha256") != managed_authority_sha256:
        raise EffectiveGlossaryError("runtime glossary attestation authority is stale")
    if attestation.get("transformation_rules_sha256") != transformation_rules_sha256:
        raise EffectiveGlossaryError("runtime glossary attestation rules are stale")
    if attestation.get("effective_snapshot_sha256") != hashlib.sha256(
        phase0_json_bytes(snapshot)
    ).hexdigest():
        raise EffectiveGlossaryError("runtime glossary attestation snapshot is stale")
    entries = snapshot.get("entries")
    if (
        not isinstance(entries, list)
        or snapshot.get("entries_sha256")
        != hashlib.sha256(phase0_json_bytes(entries)).hexdigest()
        or attestation.get("entries_sha256") != snapshot.get("entries_sha256")
    ):
        raise EffectiveGlossaryError("runtime glossary attestation entries are stale")
    unsigned = dict(attestation)
    claimed = unsigned.pop("attestation_sha256", None)
    if claimed != hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest():
        raise EffectiveGlossaryError("runtime glossary attestation digest is invalid")


__all__ = [
    "ATTESTATION_ARTIFACT_TYPE",
    "CapturedGlossaryBundle",
    "EffectiveGlossaryError",
    "build_directional_snapshot",
    "build_load_evidence",
    "build_runtime_attestation",
    "canonical_json_bytes",
    "capture_source_inventory",
    "capture_source_bundle",
    "phase0_json_bytes",
    "verify_runtime_attestation",
    "write_runtime_attestation",
]
