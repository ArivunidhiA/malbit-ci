"""Read-only administrator policy for managed Malbit installations.

Policy never enables code/runtime path overrides. It can only narrow product
behavior or select an administrator-provisioned data/model location.
"""
from __future__ import annotations

import json
import os
import platform
from pathlib import Path
from typing import Any

from platform_paths import refuse_isolated_owner_path


ALLOWED = {
    "$schema": str,
    "disable_updater": bool,
    "disable_model_downloads": bool,
    "disable_diagnostics_export": bool,
    "require_content_encryption": bool,
    "require_immutable_runtime": bool,
    "recording_enabled": bool,
    "shared_model_root": str,
    "managed_recordings_root": str,
    "managed_glossary": dict,
}

MANAGED_GLOSSARY_KEYS = {
    "authority_id": str,
    "key_id": str,
    "ed25519_public_key": str,
    "minimum_revision": int,
}


def policy_path(system: str | None = None, environ: dict[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    config = env.get("MALBIT_CONFIG_PATH")
    if config and env.get("MALBIT_PRODUCTION") != "1":
        candidate = Path(config).absolute().parent / "policy.json"
        try:
            candidate.stat()
        except FileNotFoundError:
            pass
        except OSError:
            return candidate
        else:
            return candidate
    system = (system or platform.system()).lower()
    if system == "windows":
        return Path(env.get("PROGRAMDATA", r"C:\ProgramData")) / "Malbit" / "policy.json"
    if system == "darwin":
        return Path("/Library/Application Support/Malbit/policy.json")
    return Path("/etc/malbit/policy.json")


def _validate(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RuntimeError("managed policy must be a JSON object")
    unknown = sorted(set(value) - set(ALLOWED))
    if unknown:
        raise RuntimeError("managed policy contains unsupported keys: " + ", ".join(unknown))
    for key, item in value.items():
        if not isinstance(item, ALLOWED[key]):
            raise RuntimeError(f"managed policy {key} has the wrong type")
        if key in {"shared_model_root", "managed_recordings_root"} and (
                not item or not Path(item).is_absolute()):
            raise RuntimeError(f"managed policy {key} must be an absolute path")
        if key == "managed_glossary":
            if set(item) != set(MANAGED_GLOSSARY_KEYS):
                raise RuntimeError(
                    "managed policy managed_glossary must contain exactly: "
                    + ", ".join(sorted(MANAGED_GLOSSARY_KEYS))
                )
            for field, expected_type in MANAGED_GLOSSARY_KEYS.items():
                field_value = item[field]
                if not isinstance(field_value, expected_type) or (
                    expected_type is int and isinstance(field_value, bool)
                ):
                    raise RuntimeError(
                        f"managed policy managed_glossary.{field} has the wrong type"
                    )
            if not item["authority_id"] or not item["key_id"]:
                raise RuntimeError(
                    "managed policy managed_glossary authority_id/key_id cannot be empty"
                )
            if item["minimum_revision"] < 0:
                raise RuntimeError(
                    "managed policy managed_glossary.minimum_revision cannot be negative"
                )
    return value


def parse_bytes(body: bytes) -> dict[str, Any]:
    try:
        value = json.loads(body)
    except (UnicodeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"managed policy is unreadable or invalid: {exc}") from exc
    return _validate(value)


def load(path: Path | None = None) -> dict[str, Any]:
    target = path or policy_path()
    try:
        refuse_isolated_owner_path(target)
        body = target.read_bytes()
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise RuntimeError(f"managed policy is unreadable or invalid: {exc}") from exc
    return parse_bytes(body)
