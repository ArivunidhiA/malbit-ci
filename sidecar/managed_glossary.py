"""Authenticated company glossary overrides for managed production installs.

The trust root is read only from the administrator policy location
(`/Library/Application Support/Malbit/policy.json` or
`%ProgramData%\\Malbit\\policy.json`). The company payload remains in the
per-user application-data directory and is never part of the public bundle.
"""
from __future__ import annotations

import base64
import binascii
import json
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

import enterprise_policy


ENVELOPE_FILENAME = "managed-override.v1.json"
SIGNATURE_FILENAME = "managed-override.v1.sig"
_ENVELOPE_KEYS = {
    "schema_version", "authority_id", "key_id", "revision", "payload",
}
_PAYLOAD_KEYS = {"user_dictionary", "user_vocabulary"}
_SENSITIVE_TOKEN = __import__("re").compile(
    r"(?:"
    r"(?<![A-Za-z])(?:no|not|never|without|mustn['’]?t|don['’]?t|않|없|금지)(?![A-Za-z])"
    r"|[<>≤≥±]"
    r"|\d"
    r"|(?<![A-Za-z])(?:mm|cm|m|kg|g|kpa|mpa|psi|bar|ppm|°c|celsius|percent|%)(?![A-Za-z])"
    r")",
    __import__("re").IGNORECASE,
)


class ManagedGlossaryError(RuntimeError):
    """A present managed override could not be authenticated or admitted."""


def _decode_public_key(value: str) -> Ed25519PublicKey:
    try:
        raw = base64.b64decode(value, validate=True)
    except (TypeError, ValueError, binascii.Error) as exc:
        raise ManagedGlossaryError("managed glossary trust key is invalid base64") from exc
    if len(raw) != 32:
        raise ManagedGlossaryError("managed glossary trust key must be 32 bytes")
    return Ed25519PublicKey.from_public_bytes(raw)


def _signature_bytes(body: bytes) -> bytes:
    try:
        raw = base64.b64decode(body.strip(), validate=True)
    except (TypeError, ValueError, binascii.Error) as exc:
        raise ManagedGlossaryError("managed glossary signature is missing or invalid") from exc
    if len(raw) != 64:
        raise ManagedGlossaryError("managed glossary signature must be 64 bytes")
    return raw


def _validate_dictionary(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"corrections"}:
        raise ManagedGlossaryError(
            "managed user_dictionary must contain only corrections"
        )
    rows = value["corrections"]
    if not isinstance(rows, list):
        raise ManagedGlossaryError("managed corrections must be an array")
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ManagedGlossaryError(f"managed correction {index} must be an object")
        if set(row) - {"from", "to", "lang", "case_sensitive", "space_insensitive"}:
            raise ManagedGlossaryError(f"managed correction {index} has unsupported fields")
        if not isinstance(row.get("from"), str) or not row["from"].strip():
            raise ManagedGlossaryError(f"managed correction {index} has invalid from")
        if not isinstance(row.get("to"), str) or not row["to"].strip():
            raise ManagedGlossaryError(f"managed correction {index} has invalid to")
        if row.get("lang", "any") not in {"en", "ko", "any"}:
            raise ManagedGlossaryError(f"managed correction {index} has invalid lang")
        if any(
            key in row and not isinstance(row[key], bool)
            for key in ("case_sensitive", "space_insensitive")
        ):
            raise ManagedGlossaryError(f"managed correction {index} has invalid flags")
        # Company overrides are proper-noun/term hints, not an authority for
        # safety-sensitive semantic normalization.
        if _SENSITIVE_TOKEN.search(row["from"]) or _SENSITIVE_TOKEN.search(row["to"]):
            raise ManagedGlossaryError(
                f"managed correction {index} changes safety-sensitive content"
            )
    return value


def _validate_vocabulary(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) - {"terms", "max_prompt_terms"}:
        raise ManagedGlossaryError("managed user_vocabulary has unsupported fields")
    rows = value.get("terms")
    if not isinstance(rows, list):
        raise ManagedGlossaryError("managed vocabulary terms must be an array")
    if "max_prompt_terms" in value and (
        not isinstance(value["max_prompt_terms"], int)
        or isinstance(value["max_prompt_terms"], bool)
        or not 0 <= value["max_prompt_terms"] <= 10
    ):
        raise ManagedGlossaryError("managed max_prompt_terms must be between 0 and 10")
    for index, row in enumerate(rows):
        if (
            not isinstance(row, dict)
            or set(row) - {"term", "lang", "ko"}
            or not isinstance(row.get("term"), str)
            or not row["term"].strip()
            or row.get("lang", "en") not in {"en", "ko", "any"}
            or ("ko" in row and not isinstance(row["ko"], str))
        ):
            raise ManagedGlossaryError(f"managed vocabulary term {index} is invalid")
    return value


def verify_package(
    directory: Path,
    trust: dict[str, Any],
) -> dict[str, Any]:
    """Verify and return an immutable-ready managed payload.

    The detached signature covers the exact envelope bytes. Authority, key and
    minimum revision are bound by the administrator policy, so replacing the
    package, trust key, or an older signed revision fails closed.
    """
    envelope_path = directory / ENVELOPE_FILENAME
    signature_path = directory / SIGNATURE_FILENAME
    try:
        body = envelope_path.read_bytes()
    except OSError as exc:
        raise ManagedGlossaryError("managed glossary envelope is unreadable") from exc
    try:
        signature_body = signature_path.read_bytes()
    except OSError as exc:
        raise ManagedGlossaryError("managed glossary signature is missing or invalid") from exc
    return verify_package_bytes(body, signature_body, trust)


def verify_package_bytes(
    body: bytes,
    signature_body: bytes,
    trust: dict[str, Any],
) -> dict[str, Any]:
    """Verify a package captured by an external descriptor-owned reader."""
    try:
        envelope = json.loads(body)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ManagedGlossaryError("managed glossary envelope is unreadable") from exc
    if not isinstance(envelope, dict) or set(envelope) != _ENVELOPE_KEYS:
        raise ManagedGlossaryError("managed glossary envelope has an unsupported shape")
    if type(envelope["schema_version"]) is not int or envelope["schema_version"] != 1:
        raise ManagedGlossaryError("managed glossary schema version is unsupported")
    if envelope["authority_id"] != trust.get("authority_id"):
        raise ManagedGlossaryError("managed glossary authority is not trusted")
    if envelope["key_id"] != trust.get("key_id"):
        raise ManagedGlossaryError("managed glossary key is not trusted")
    revision = envelope["revision"]
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 0:
        raise ManagedGlossaryError("managed glossary revision is invalid")
    minimum = trust.get("minimum_revision")
    if not isinstance(minimum, int) or isinstance(minimum, bool) or minimum < 0:
        raise ManagedGlossaryError("managed glossary minimum revision is invalid")
    if revision < minimum:
        raise ManagedGlossaryError("managed glossary revision is below administrator minimum")
    key = _decode_public_key(trust.get("ed25519_public_key", ""))
    try:
        key.verify(_signature_bytes(signature_body), body)
    except InvalidSignature as exc:
        raise ManagedGlossaryError("managed glossary signature verification failed") from exc
    payload = envelope["payload"]
    if not isinstance(payload, dict) or set(payload) != _PAYLOAD_KEYS:
        raise ManagedGlossaryError("managed glossary payload has an unsupported shape")
    return {
        "revision": revision,
        "authority_id": envelope["authority_id"],
        "key_id": envelope["key_id"],
        "user_dictionary": _validate_dictionary(payload["user_dictionary"]),
        "user_vocabulary": _validate_vocabulary(payload["user_vocabulary"]),
    }


def load_optional(directory: Path, *, production: bool) -> dict[str, Any] | None:
    """Load an optional package, rejecting every untrusted present package."""
    envelope = directory / ENVELOPE_FILENAME
    signature = directory / SIGNATURE_FILENAME
    if not envelope.exists() and not signature.exists():
        return None
    try:
        trust = enterprise_policy.load().get("managed_glossary")
    except RuntimeError as exc:
        raise ManagedGlossaryError(
            "administrator policy for managed glossary is invalid"
        ) from exc
    if not isinstance(trust, dict):
        raise ManagedGlossaryError(
            "managed glossary package is present without an administrator trust root"
        )
    return verify_package(directory, trust)
