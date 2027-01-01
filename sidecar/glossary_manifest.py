"""Verify exact signed-base glossary bytes and nonzero entry counts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


EXPECTED_PATHS = {
    "protected_terms.json", "domain_glossary.json",
    "user_dictionary.json", "user_vocabulary.json",
    "source_side_ko_only.json",
}


def _manifest_rows(manifest: object) -> tuple[list[dict[str, Any]] | None, str | None]:
    if (
        not isinstance(manifest, dict)
        or set(manifest) != {"schema_version", "files"}
        or type(manifest.get("schema_version")) is not int
        or manifest.get("schema_version") != 1
    ):
        return None, "manifest_shape"
    rows = manifest.get("files")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        return None, "glossary_inventory_mismatch"
    paths = [row.get("path") for row in rows]
    if (
        len(paths) != len(EXPECTED_PATHS)
        or any(not isinstance(path, str) for path in paths)
        or set(paths) != EXPECTED_PATHS
    ):
        return None, "glossary_inventory_mismatch"
    return rows, None


def verify_glossary(directory: Path, manifest_path: Path | None = None) -> dict[str, Any]:
    manifest_path = manifest_path or directory / "base-glossary-manifest.v1.json"
    reasons: list[str] = []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"valid": False, "invalid_reasons": [f"manifest_unreadable:{exc}"], "files": []}
    rows, shape_error = _manifest_rows(manifest)
    if shape_error is not None:
        return {"valid": False, "invalid_reasons": [shape_error], "files": []}
    assert rows is not None
    results = []
    for row in rows:
        required = {"path", "sha256", "json_type", "count_path", "expected_count"}
        if set(row) != required:
            reasons.append(f"entry_shape:{row.get('path')}")
            continue
        if (
            row["json_type"] not in {"array", "object"}
            or type(row["expected_count"]) is not int
            or row["count_path"] is not None
            and not isinstance(row["count_path"], str)
        ):
            reasons.append(f"entry_shape:{row.get('path')}")
            continue
        path = Path(row["path"])
        if path.is_absolute() or len(path.parts) != 1:
            reasons.append(f"unsafe_path:{row['path']}")
            continue
        target = directory / path
        try:
            raw = target.read_bytes()
            value = json.loads(raw)
        except (OSError, json.JSONDecodeError) as exc:
            reasons.append(f"file_unreadable:{row['path']}:{exc}")
            continue
        digest = hashlib.sha256(raw).hexdigest()
        if digest != row["sha256"]:
            reasons.append(f"digest_mismatch:{row['path']}")
        expected_type = list if row["json_type"] == "array" else dict
        if not isinstance(value, expected_type):
            reasons.append(f"json_type_mismatch:{row['path']}")
            continue
        counted = value
        if row["count_path"] is not None:
            counted = value.get(row["count_path"]) if isinstance(value, dict) else None
        count = len(counted) if isinstance(counted, (list, dict)) else -1
        if row["expected_count"] <= 0 or count != row["expected_count"]:
            reasons.append(f"count_mismatch:{row['path']}:{count}/{row['expected_count']}")
        results.append({"path": row["path"], "sha256": digest, "count": count})
    return {"valid": not reasons, "invalid_reasons": reasons, "files": results}


def verify_glossary_bytes(
    manifest_bytes: bytes,
    source_bytes: dict[str, bytes],
) -> dict[str, Any]:
    """Verify the same manifest contract without reopening filesystem paths."""
    reasons: list[str] = []
    try:
        manifest = json.loads(manifest_bytes)
    except (UnicodeError, json.JSONDecodeError) as exc:
        return {"valid": False, "invalid_reasons": [f"manifest_unreadable:{exc}"], "files": []}
    rows, shape_error = _manifest_rows(manifest)
    if shape_error is not None or set(source_bytes) != EXPECTED_PATHS:
        return {"valid": False, "invalid_reasons": ["glossary_inventory_mismatch"], "files": []}
    assert rows is not None
    results = []
    for row in rows:
        required = {"path", "sha256", "json_type", "count_path", "expected_count"}
        if not isinstance(row, dict) or set(row) != required:
            reasons.append(f"entry_shape:{row.get('path') if isinstance(row, dict) else None}")
            continue
        if (
            row["json_type"] not in {"array", "object"}
            or type(row["expected_count"]) is not int
            or row["count_path"] is not None
            and not isinstance(row["count_path"], str)
        ):
            reasons.append(f"entry_shape:{row.get('path')}")
            continue
        path = Path(row["path"])
        if path.is_absolute() or len(path.parts) != 1:
            reasons.append(f"unsafe_path:{row['path']}")
            continue
        raw = source_bytes.get(row["path"])
        try:
            value = json.loads(raw) if isinstance(raw, bytes) else None
        except (UnicodeError, json.JSONDecodeError) as exc:
            reasons.append(f"file_unreadable:{row['path']}:{exc}")
            continue
        if raw is None:
            reasons.append(f"file_unreadable:{row['path']}:missing")
            continue
        digest = hashlib.sha256(raw).hexdigest()
        if digest != row["sha256"]:
            reasons.append(f"digest_mismatch:{row['path']}")
        expected_type = list if row["json_type"] == "array" else dict
        if not isinstance(value, expected_type):
            reasons.append(f"json_type_mismatch:{row['path']}")
            continue
        counted = value
        if row["count_path"] is not None:
            counted = value.get(row["count_path"]) if isinstance(value, dict) else None
        count = len(counted) if isinstance(counted, (list, dict)) else -1
        if row["expected_count"] <= 0 or count != row["expected_count"]:
            reasons.append(f"count_mismatch:{row['path']}:{count}/{row['expected_count']}")
        results.append({"path": row["path"], "sha256": digest, "count": count})
    return {"valid": not reasons, "invalid_reasons": reasons, "files": results}
