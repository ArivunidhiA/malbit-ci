"""Versioned, bounded error/reason codes for the sidecar WebSocket protocol."""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

REGISTRY_PATH = Path(__file__).with_name("error-reason-registry-v1.json")
_CODE_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")


def _load_registry() -> tuple[int, Mapping[str, Mapping[str, Any]]]:
    with REGISTRY_PATH.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if raw.get("registryVersion") != 1:
        raise RuntimeError("unsupported sidecar error registry version")
    if raw.get("unknownCodePolicy") != "reject":
        raise RuntimeError("sidecar error registry must reject unknown codes")
    entries = raw.get("codes")
    if not isinstance(entries, dict) or not entries:
        raise RuntimeError("sidecar error registry has no codes")

    checked: dict[str, Mapping[str, Any]] = {}
    for code, entry in entries.items():
        if not isinstance(code, str) or not _CODE_RE.fullmatch(code):
            raise RuntimeError(f"invalid sidecar error code: {code!r}")
        if not isinstance(entry, dict):
            raise RuntimeError(f"invalid registry entry for {code}")
        if not isinstance(entry.get("defaultError"), str) or not entry["defaultError"].strip():
            raise RuntimeError(f"missing defaultError for {code}")
        if not isinstance(entry.get("recoverable"), bool):
            raise RuntimeError(f"missing recoverable flag for {code}")
        checked[code] = MappingProxyType(dict(entry))
    return raw["registryVersion"], MappingProxyType(checked)


REGISTRY_VERSION, ERROR_CODES = _load_registry()


def is_registered_error_code(code: object) -> bool:
    return isinstance(code, str) and code in ERROR_CODES


def error_message(code: str, error: str | None = None, **fields: Any) -> dict[str, Any]:
    """Build a compatible protocol error or reject an unregistered code.

    ``error`` remains the human-readable compatibility field.  New consumers
    should branch only on ``code``; detail text can change without expanding
    the protocol's reason vocabulary.
    """
    if not is_registered_error_code(code):
        raise ValueError(f"unregistered sidecar error code: {code!r}")
    entry = ERROR_CODES[code]
    human = error if isinstance(error, str) and error.strip() else entry["defaultError"]
    return {
        **fields,
        "type": "error",
        "code": code,
        "error": human,
        "recoverable": entry["recoverable"],
    }


def validate_error_message(message: Mapping[str, Any]) -> None:
    """Fail closed if an outbound error lacks a bounded code or compatibility text."""
    if message.get("type") != "error":
        return
    code = message.get("code")
    if not is_registered_error_code(code):
        raise ValueError(f"unregistered sidecar error code: {code!r}")
    if not isinstance(message.get("error"), str) or not message["error"].strip():
        raise ValueError(f"sidecar error {code!r} has no human compatibility text")
