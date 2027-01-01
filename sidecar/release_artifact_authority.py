"""Shared strict-v2 model/profile release authority.

This module is shipped with the sidecar.  Production callers provide the
fixed, code-signed bundle paths; there is deliberately no key discovery or
legacy alias fallback here.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
from typing import Any


SUPPORTED_PLATFORMS = frozenset({"macos-arm64", "windows-x86_64"})
ARTIFACT_KINDS = frozenset({"asr-model", "translation-model", "runtime-helper"})
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._-]{0,127}$")
_RUNTIME = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._:/-]{0,255}$")


class AuthorityError(ValueError):
    pass


_VERIFIED_AUTHORITY_SEAL = object()


class VerifiedReleaseAuthority(dict):
    """Non-JSON proof type created only after both signatures validate."""

    def __init__(self, value: dict[str, Any], *, _seal: object) -> None:
        if _seal is not _VERIFIED_AUTHORITY_SEAL:
            raise AuthorityError("verified authority objects require signature verification")
        super().__init__(value)


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise AuthorityError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _constant(value: str) -> None:
    raise AuthorityError(f"non-finite JSON number: {value}")


def load_json_bytes(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_constant
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise AuthorityError(f"{label} is not strict UTF-8 JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise AuthorityError(f"{label} must be a JSON object")
    return value


def canonical_json_sha256(value: dict[str, Any]) -> str:
    try:
        body = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError, OverflowError) as exc:
        raise AuthorityError("authority cannot be serialized canonically") from exc
    return hashlib.sha256(body).hexdigest()


def selected_profile_sha256(profile: dict[str, Any]) -> str:
    return canonical_json_sha256(profile)


def _exact(value: Any, keys: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        actual = set(value) if isinstance(value, dict) else set()
        raise AuthorityError(
            f"{label} keys differ: missing={sorted(keys-actual)}, "
            f"unknown={sorted(actual-keys)}"
        )
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise AuthorityError(f"{label} must be a non-empty trimmed string")
    return value


def _safe_id(value: Any, label: str) -> str:
    value = _text(value, label)
    if not _SAFE_ID.fullmatch(value):
        raise AuthorityError(f"{label} is not a safe stable ID")
    return value


def _sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value) or value == "0" * 64:
        raise AuthorityError(f"{label} must be a non-zero lowercase SHA-256")
    return value


def _positive(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise AuthorityError(f"{label} must be a positive integer")
    return value


def _identity(value: Any, label: str) -> dict[str, Any]:
    value = _exact(value, {
        "candidate_id", "source_git_commit", "app_version", "release_tag",
        "release_sequence",
    }, label)
    _safe_id(value["candidate_id"], f"{label}.candidate_id")
    if not isinstance(value["source_git_commit"], str) or not _HEX40.fullmatch(
        value["source_git_commit"]
    ):
        raise AuthorityError(f"{label}.source_git_commit must be 40 lowercase hex")
    version = _text(value["app_version"], f"{label}.app_version")
    if value["release_tag"] != f"v{version}":
        raise AuthorityError(f"{label}.release_tag does not match app_version")
    _positive(value["release_sequence"], f"{label}.release_sequence")
    return value


def _runtime_name(value: Any, label: str) -> str:
    value = _text(value, label)
    if not _RUNTIME.fullmatch(value) or "//" in value or any(
        part in {"", ".", ".."} for part in value.split("/")
    ):
        raise AuthorityError(f"{label} is not a safe runtime name")
    return value


def _signature(document: bytes, signature: bytes, key: bytes, label: str) -> str:
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        raw_key = base64.b64decode(key.strip(), validate=True)
        raw_signature = base64.b64decode(signature.strip(), validate=True)
        if len(raw_key) != 32 or len(raw_signature) != 64:
            raise ValueError("wrong Ed25519 key/signature length")
        Ed25519PublicKey.from_public_bytes(raw_key).verify(raw_signature, document)
    except Exception as exc:
        raise AuthorityError(f"{label} signature is invalid") from exc
    return hashlib.sha256(raw_key).hexdigest()


def _artifact_schema(value: dict[str, Any], platform: str) -> dict[str, dict[str, Any]]:
    artifacts = value.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise AuthorityError("model manifest artifacts must be non-empty")
    result: dict[str, dict[str, Any]] = {}
    runtime_names: set[str] = set()
    destinations: set[str] = set()
    for index, raw in enumerate(artifacts):
        label = f"model artifact[{index}]"
        if not isinstance(raw, dict):
            raise AuthorityError(f"{label} must be an object")
        has_url, has_parts = "url" in raw, "parts" in raw
        keys = {
            "id", "kind", "version", "platform", "bytes", "sha256", "license",
            "format", "destination", "runtime_name", "minimum_app_version",
            "url" if has_url else "parts",
        }
        if has_url == has_parts:
            raise AuthorityError(f"{label} must declare exactly one of url or parts")
        if raw.get("format") == "zip":
            keys |= {"extracted_bytes", "content_manifest_sha256"}
        row = _exact(raw, keys, label)
        identifier = _safe_id(row["id"], f"{label}.id")
        if identifier in result:
            raise AuthorityError("model artifact IDs must be unique")
        kind = row["kind"]
        if kind not in ARTIFACT_KINDS:
            raise AuthorityError(f"{label}.kind is unsupported")
        runtime = _runtime_name(row["runtime_name"], f"{label}.runtime_name")
        if runtime.casefold() in runtime_names:
            raise AuthorityError("model artifact runtime names must be unique")
        runtime_names.add(runtime.casefold())
        destination = _text(row["destination"], f"{label}.destination")
        if destination.startswith(("/", "\\")) or "\\" in destination or any(
            part in {"", ".", ".."} for part in destination.split("/")
        ):
            raise AuthorityError(f"{label}.destination is unsafe")
        if destination.casefold() in destinations:
            raise AuthorityError("model artifact destinations must be unique")
        destinations.add(destination.casefold())
        if row["platform"] not in {platform, "all"}:
            raise AuthorityError(f"{label}.platform does not match {platform}")
        if row["format"] not in {"file", "zip"}:
            raise AuthorityError(f"{label}.format is unsupported")
        _positive(row["bytes"], f"{label}.bytes")
        _sha(row["sha256"], f"{label}.sha256")
        _text(row["version"], f"{label}.version")
        _text(row["license"], f"{label}.license")
        _text(row["minimum_app_version"], f"{label}.minimum_app_version")
        if has_url:
            _text(row["url"], f"{label}.url")
        else:
            parts = row["parts"]
            if not isinstance(parts, list) or not parts:
                raise AuthorityError(f"{label}.parts must be non-empty")
            total = 0
            for part_index, part in enumerate(parts):
                part = _exact(part, {"id", "index", "url", "bytes", "sha256"},
                              f"{label}.parts[{part_index}]")
                _safe_id(part["id"], f"{label}.parts[{part_index}].id")
                if part["index"] != part_index:
                    raise AuthorityError(f"{label} part indexes must match array order")
                total += _positive(part["bytes"], f"{label}.parts[{part_index}].bytes")
                _sha(part["sha256"], f"{label}.parts[{part_index}].sha256")
                _text(part["url"], f"{label}.parts[{part_index}].url")
            if total != row["bytes"]:
                raise AuthorityError(f"{label}.parts byte sum differs")
        if row["format"] == "zip":
            _positive(row["extracted_bytes"], f"{label}.extracted_bytes")
            _sha(row["content_manifest_sha256"], f"{label}.content_manifest_sha256")
        result[identifier] = row
    return result


def validate_model_manifest(value: dict[str, Any], platform: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    _exact(value, {"schema_version", "release_identity", "release", "artifacts", "smoke_tests"}, "model manifest")
    if value["schema_version"] != 2:
        raise AuthorityError("strict production requires model manifest schema_version 2")
    identity = _identity(value["release_identity"], "model manifest.release_identity")
    _safe_id(value["release"], "model manifest.release")
    artifacts = _artifact_schema(value, platform)
    tests = value["smoke_tests"]
    if not isinstance(tests, list) or not tests:
        raise AuthorityError("model manifest smoke_tests must be non-empty")
    for index, raw in enumerate(tests):
        keys = {"path", "minimum_bytes"} | ({"magic_hex"} if isinstance(raw, dict) and "magic_hex" in raw else set())
        row = _exact(raw, keys, f"smoke test[{index}]")
        _text(row["path"], f"smoke test[{index}].path")
        _positive(row["minimum_bytes"], f"smoke test[{index}].minimum_bytes")
    return identity, artifacts


def validate_profile_policy(value: dict[str, Any], platform: str,
                            artifacts: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    _exact(value, {"schema_version", "release_identity", "selection_policy", "model_manifests", "profiles"}, "profile policy")
    if value["schema_version"] != 2:
        raise AuthorityError("strict production requires profile policy schema_version 2")
    identity = _identity(value["release_identity"], "profile policy.release_identity")
    if value["selection_policy"] != "certified-only":
        raise AuthorityError("profile policy must be certified-only")
    bindings = value["model_manifests"]
    if not isinstance(bindings, dict) or platform not in bindings:
        raise AuthorityError(f"profile policy has no {platform} model binding")
    for name, raw in bindings.items():
        if name not in SUPPORTED_PLATFORMS:
            raise AuthorityError(f"unknown model binding platform: {name}")
        row = _exact(raw, {"canonical_sha256", "release"}, f"model_manifests.{name}")
        _sha(row["canonical_sha256"], f"model_manifests.{name}.canonical_sha256")
        _safe_id(row["release"], f"model_manifests.{name}.release")
    profiles = value["profiles"]
    if not isinstance(profiles, list) or not profiles:
        raise AuthorityError("profile policy profiles must be non-empty")
    indexed: dict[str, dict[str, Any]] = {}
    for index, profile in enumerate(profiles):
        label = f"profile[{index}]"
        profile = _exact(profile, {"id", "rank", "description", "hardware", "models", "local_calibration_gates", "platforms", "certification"}, label)
        profile_id = _safe_id(profile["id"], f"{label}.id")
        if profile_id in indexed:
            raise AuthorityError("profile IDs must be unique")
        models = _exact(profile["models"], {"asr", "translation"}, f"{label}.models")
        for role in ("asr", "translation"):
            raw = models[role]
            keys = {"artifact_id", "name"} | ({"quantization"} if isinstance(raw, dict) and "quantization" in raw else set())
            model = _exact(raw, keys, f"{label}.models.{role}")
            artifact_id = _safe_id(model["artifact_id"], f"{label}.models.{role}.artifact_id")
            artifact = artifacts.get(artifact_id)
            if artifact is None or artifact["kind"] != f"{role}-model":
                raise AuthorityError(f"{label}.{role} references the wrong signed artifact kind")
            if model["name"] != artifact["runtime_name"]:
                raise AuthorityError(f"{label}.{role} runtime name differs from signed artifact")
        platform_row = profile["platforms"].get(platform) if isinstance(profile["platforms"], dict) else None
        certification = profile["certification"].get(platform) if isinstance(profile["certification"], dict) else None
        if platform_row is not None:
            if not isinstance(platform_row, dict) or not isinstance(certification, dict):
                raise AuthorityError(f"{label} platform certification is malformed")
            runtime_id = platform_row.get("runtime_artifact")
            if runtime_id is not None:
                runtime = artifacts.get(runtime_id)
                if runtime is None or runtime["kind"] != "runtime-helper":
                    raise AuthorityError(f"{label} runtime_artifact is not a signed runtime-helper")
        indexed[profile_id] = profile
    return identity, indexed


def profile_policy_v3_signature_payload(document: bytes) -> bytes:
    """New signatures never reinterpret the legacy raw-document domain."""
    return b"MALBIT-PROFILE-POLICY-V3\0" + document


def validate_profile_policy_v3(value: dict[str, Any], platform: str,
                               artifacts: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Staged signed edges only; does not authorize installation or handoff."""
    _exact(value, {"schema_version", "release_identity", "selection_policy",
                   "model_manifests", "profiles", "asr_failover"}, "v3 profile policy")
    if type(value["schema_version"]) is not int or value["schema_version"] != 3:
        raise AuthorityError("failover policy requires schema_version 3")
    # Reuse, rather than relax, every existing profile/manifest identity check.
    legacy = {key: item for key, item in value.items() if key != "asr_failover"}
    legacy["schema_version"] = 2
    identity, profiles = validate_profile_policy(legacy, platform, artifacts)
    edges = value["asr_failover"]
    if not isinstance(edges, list):
        raise AuthorityError("asr_failover must be an explicit list")
    sources = set()
    targets = set()
    for edge in edges:
        _exact(edge, {"platform", "primary_profile_id", "fallback_profile_id"}, "asr_failover edge")
        edge_platform = edge["platform"]
        if not isinstance(edge_platform, str) or edge_platform not in SUPPORTED_PLATFORMS or edge_platform not in value["model_manifests"]:
            raise AuthorityError("failover platform is not a signed model binding")
        primary_id = _safe_id(edge["primary_profile_id"], "failover primary")
        fallback_id = _safe_id(edge["fallback_profile_id"], "failover fallback")
        source = (edge_platform, primary_id)
        target = (edge_platform, fallback_id)
        if primary_id == fallback_id or source in sources:
            raise AuthorityError("failover must have one distinct target per primary")
        sources.add(source)
        targets.add(target)
        primary, fallback = profiles.get(primary_id), profiles.get(fallback_id)
        if primary is None or fallback is None:
            raise AuthorityError("failover endpoint profile is absent")
        runtimes = []
        for profile in (primary, fallback):
            runtime = profile["platforms"].get(edge_platform)
            certification = profile["certification"].get(edge_platform)
            if not isinstance(runtime, dict) or not isinstance(certification, dict) or certification.get("status") != "passed":
                raise AuthorityError("failover endpoints require platform certification")
            runtimes.append(runtime)
        if primary["models"]["translation"] != fallback["models"]["translation"] or runtimes[0].get("translation_runtime") != runtimes[1].get("translation_runtime"):
            raise AuthorityError("failover must preserve exact translation selection")
        if runtimes[0].get("stt_engine") != "mlx-whisper" or runtimes[1].get("stt_engine") != "whisper.cpp":
            raise AuthorityError("failover edge must be MLX to portable Whisper")
        # Artifact descriptors belong to the manifest being verified. Other
        # platform edges are checked against their own bound manifest there.
        if edge_platform == platform:
            model = artifacts[fallback["models"]["asr"]["artifact_id"]]
            helper = artifacts.get(runtimes[1].get("runtime_artifact"))
            if model["format"] != "file" or not isinstance(helper, dict) or helper.get("kind") != "runtime-helper" or helper.get("format") != "file" or helper.get("platform") != platform:
                raise AuthorityError("portable failover requires exact file model and platform helper")
    if sources & targets:
        raise AuthorityError("failover chains and cycles are not authorized")
    return identity, profiles


def verify_release_authority(*, model_path: Path, model_signature_path: Path,
                             model_public_key_path: Path, profile_path: Path,
                             profile_signature_path: Path, profile_public_key_path: Path,
                             platform: str, expected_identity: dict[str, Any] | None = None,
                             profile_policy_version: int = 2) -> dict[str, Any]:
    if platform not in SUPPORTED_PLATFORMS:
        raise AuthorityError(f"unsupported platform: {platform}")
    model_raw = model_path.read_bytes()
    profile_raw = profile_path.read_bytes()
    model_key_fp = _signature(model_raw, model_signature_path.read_bytes(), model_public_key_path.read_bytes(), "model manifest")
    if type(profile_policy_version) is not int or profile_policy_version not in (2, 3):
        raise AuthorityError("unsupported profile signature domain")
    profile_payload = (profile_policy_v3_signature_payload(profile_raw)
                       if profile_policy_version == 3 else profile_raw)
    profile_key_fp = _signature(profile_payload, profile_signature_path.read_bytes(), profile_public_key_path.read_bytes(), "profile policy")
    return _verified_documents(model_raw, profile_raw, model_key_fp, profile_key_fp,
                               platform, expected_identity, profile_policy_version)


def verify_release_authority_snapshots(*, model_raw, model_signature, model_public_key,
                                      profile_raw, profile_signature, profile_public_key,
                                      platform, expected_identity, profile_policy_version):
    """Same signature/domain/schema verifier for fixed-path bounded snapshots.

    Bundle caller still owns public-key/path trust. Raw bytes alone never confer
    authority; both signatures and current identity must validate as before.
    """
    if platform not in SUPPORTED_PLATFORMS:
        raise AuthorityError("unsupported bounded authority platform")
    for raw, limit in ((model_raw, 1048576), (profile_raw, 1048576),
                       (model_signature, 1024), (profile_signature, 1024),
                       (model_public_key, 1024), (profile_public_key, 1024)):
        if type(raw) is not bytes or not 0 < len(raw) <= limit:
            raise AuthorityError("bounded authority snapshot refused")
    model_key_fp = _signature(model_raw, model_signature, model_public_key, "model manifest")
    if type(profile_policy_version) is not int or profile_policy_version not in (2, 3):
        raise AuthorityError("unsupported profile signature domain")
    profile_payload = (profile_policy_v3_signature_payload(profile_raw)
                       if profile_policy_version == 3 else profile_raw)
    profile_key_fp = _signature(profile_payload, profile_signature, profile_public_key, "profile policy")
    return _verified_documents(model_raw, profile_raw, model_key_fp, profile_key_fp,
                               platform, expected_identity, profile_policy_version)


def _verified_documents(model_raw, profile_raw, model_key_fp, profile_key_fp,
                        platform, expected_identity, profile_policy_version):
    model = load_json_bytes(model_raw, "model manifest")
    profile = load_json_bytes(profile_raw, "profile policy")
    model_identity, artifacts = validate_model_manifest(model, platform)
    validator = validate_profile_policy_v3 if profile_policy_version == 3 else validate_profile_policy
    profile_identity, profiles = validator(profile, platform, artifacts)
    if model_identity != profile_identity:
        raise AuthorityError("model/profile release identities differ")
    if expected_identity is not None and model_identity != expected_identity:
        raise AuthorityError("signed release identity differs from the running application")
    model_digest = canonical_json_sha256(model)
    profile_digest = canonical_json_sha256(profile)
    binding = profile["model_manifests"][platform]
    if binding["canonical_sha256"] != model_digest or binding["release"] != model["release"]:
        raise AuthorityError("profile policy does not authorize this exact model manifest")
    descriptors = {
        identifier: {
            "id": identifier, "kind": row["kind"], "runtime_name": row["runtime_name"],
            "destination": row["destination"], "bytes": row["bytes"],
            "sha256": row["sha256"], "format": row["format"],
        }
        for identifier, row in artifacts.items()
    }
    verified = VerifiedReleaseAuthority({
        "schema_version": 1,
        "valid": True,
        "platform": platform,
        "release_identity": model_identity,
        "model_release": model["release"],
        "model_manifest_canonical_sha256": model_digest,
        "profile_policy_canonical_sha256": profile_digest,
        "model_key_fingerprint": model_key_fp,
        "profile_key_fingerprint": profile_key_fp,
        "artifacts": descriptors,
        "profiles": profiles,
        "model_document": model,
        "profile_document": profile,
    }, _seal=_VERIFIED_AUTHORITY_SEAL)
    if profile_policy_version == 3:
        verified["staged_profile_policy_version"] = 3
    return verified


def verified_failover_install_receipt(authority, primary_profile_id):
    """Prepare-only signed pair receipt, never an inference/handoff grant."""
    if (not isinstance(authority, VerifiedReleaseAuthority)
            or type(authority.get("staged_profile_policy_version")) is not int
            or authority.get("staged_profile_policy_version") != 3):
        raise AuthorityError("fallback installation requires verified v3 authority")
    platform = authority["platform"]
    edges = [edge for edge in authority["profile_document"]["asr_failover"]
             if edge["platform"] == platform and edge["primary_profile_id"] == primary_profile_id]
    if len(edges) != 1:
        raise AuthorityError("no unique signed fallback edge for this primary and platform")
    fallback_id = edges[0]["fallback_profile_id"]
    profiles = [authority["profiles"][identifier]
                for identifier in (primary_profile_id, fallback_id)]
    model_ids = sorted({profile["models"][role]["artifact_id"]
                        for profile in profiles for role in ("asr", "translation")})
    helper_ids = sorted({profile["platforms"][platform]["runtime_artifact"]
                         for profile in profiles
                         if "runtime_artifact" in profile["platforms"][platform]})
    receipt = {
        "schema_version": 2,
        "release_identity": dict(authority["release_identity"]),
        "model_release": authority["model_release"],
        "model_manifest_canonical_sha256": authority["model_manifest_canonical_sha256"],
        "profile_policy_canonical_sha256": authority["profile_policy_canonical_sha256"],
        "platform": platform,
        "primary_profile_id": primary_profile_id,
        "fallback_profile_id": fallback_id,
        "selected_profile_sha256": {profile["id"]: selected_profile_sha256(profile)
                                    for profile in profiles},
        "selected_artifact_ids": model_ids,
        "runtime_helper_ids": helper_ids,
    }
    primary_digest = authority.get("paired_primary_policy_canonical_sha256")
    if primary_digest is not None:
        _sha(primary_digest, "paired primary policy digest")
        receipt["schema_version"] = 3
        receipt["primary_profile_policy_canonical_sha256"] = primary_digest
    return receipt



def validate_failover_install_receipt(authority, primary_profile_id, receipt):
    """Compare closed receipt to fresh authority, not receipt-selected IDs."""
    expected = verified_failover_install_receipt(authority, primary_profile_id)
    _exact(receipt, set(expected), "fallback installed selection")
    if (type(receipt["schema_version"]) is not int or receipt["schema_version"] != expected["schema_version"]
            or canonical_json_sha256(receipt) != canonical_json_sha256(expected)):
        raise AuthorityError("fallback installed selection differs from signed pair authority")
    return expected


def verified_profile_tuple(authority: dict[str, Any], profile_id: str) -> dict[str, Any]:
    if authority.get("staged_profile_policy_version") == 3:
        raise AuthorityError("v3 failover installation and runtime acquisition are not implemented")
    profile = authority["profiles"].get(profile_id)
    if not isinstance(profile, dict):
        raise AuthorityError(f"unknown profile: {profile_id}")
    platform = authority["platform"]
    certification = profile.get("certification", {}).get(platform, {})
    if certification.get("status") != "passed":
        raise AuthorityError(f"profile {profile_id} is not certified for {platform}")
    models = profile["models"]
    ids = [models["asr"]["artifact_id"], models["translation"]["artifact_id"]]
    runtime_id = profile["platforms"][platform].get("runtime_artifact")
    if runtime_id is not None:
        ids.append(runtime_id)
    return {
        "profile_id": profile_id,
        "selected_profile_sha256": selected_profile_sha256(profile),
        "artifact_ids": ids,
        "artifacts": {identifier: authority["artifacts"][identifier] for identifier in ids},
        "runtime": profile["platforms"][platform],
    }
