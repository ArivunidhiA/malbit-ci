#!/usr/bin/env python3
"""Freeze a balanced, bidirectional FLEURS public regression control.

This builder is deliberately separate from the private meeting-review corpus.
It selects one Korean recording and one English recording for each of 50 shared
FLEURS sentence ids, producing 50 KO->EN and 50 EN->KO cases.  Selection is
deterministic and happens without running ASR, MT, or any audio playback.

The locally downloaded FLEURS audio is embedded in pinned Parquet shards.  A
case therefore records a content-addressed locator (Parquet SHA-256 + upstream
audio filename + metadata-row SHA-256) rather than pretending the embedded WAV
has been independently extracted and hashed.  A later runner can resolve that
locator, but it may not change the frozen selection.

This is public regression evidence only.  It is never training data, never a
private-domain gold set, and model-training contamination is declared unknown.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = ROOT / "eval" / "data" / "fleurs-ko-en"
DEFAULT_CATALOG = ROOT / "eval" / "manifests" / "public-datasets.v1.json"
DEFAULT_OUTPUT = ROOT / "review" / "public_controls" / "fleurs-bidirectional-50x2.v1.json"

DATASET_ID = "fleurs-ko-en"
MANIFEST_ID = "fleurs-bidirectional-public-control-50x2-v1"
SELECTION_SEED = "malbit-fleurs-public-control-v1"
SPLIT = "test"
CASES_PER_DIRECTION = 50
SAMPLE_RATE = 16_000
EXPECTED_LICENSE = "CC-BY-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
LANGUAGES = {
    "ko": {"locale": "ko_kr", "target": "en", "direction": "ko-en"},
    "en": {"locale": "en_us", "target": "ko", "direction": "en-ko"},
}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_REVISION_RE = re.compile(r"^[0-9a-f]{40,64}$")
_AUDIO_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.wav$")


class PublicControlError(ValueError):
    """The control cannot be frozen without violating its evidence contract."""


@dataclass(frozen=True)
class FleursRow:
    sentence_id: str
    audio_filename: str
    transcript: str
    num_samples: int
    gender: str
    source_line: int
    metadata_row_sha256: str

    @property
    def duration_seconds(self) -> float:
        return self.num_samples / SAMPLE_RATE


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_value(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT.resolve()))
    except ValueError:
        return str(resolved)


def _metadata_path(data_root: Path, locale: str) -> Path:
    return data_root / "data" / locale / f"{SPLIT}.tsv"


def _parquet_path(data_root: Path, locale: str) -> Path:
    return data_root / "parquet-data" / locale / f"{SPLIT}-00000-of-00001.parquet"


def _parse_metadata(path: Path) -> list[FleursRow]:
    if not path.is_file():
        raise PublicControlError(f"missing FLEURS metadata: {path}")

    rows: list[FleursRow] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for line_number, fields in enumerate(reader, 1):
            # Most FLEURS export rows have seven columns. A small number omit
            # the normalized-transcription column and have six. The fields we
            # need are stable at the front (id/file/raw text) and back
            # (sample-count/gender), so accepting exactly these two shapes is
            # both faithful to the pinned export and fail-closed otherwise.
            if len(fields) not in {6, 7}:
                raise PublicControlError(
                    f"{path}:{line_number}: expected 6 or 7 TSV fields, found {len(fields)}"
                )
            sentence_id = fields[0].strip()
            audio_filename = fields[1].strip()
            transcript = fields[2].strip()
            sample_text = fields[-2].strip()
            gender = fields[-1].strip()
            if not sentence_id:
                raise PublicControlError(f"{path}:{line_number}: empty sentence id")
            if not _AUDIO_NAME_RE.fullmatch(audio_filename):
                raise PublicControlError(f"{path}:{line_number}: unsafe or non-WAV audio filename")
            if not transcript:
                raise PublicControlError(f"{path}:{line_number}: empty transcript")
            try:
                num_samples = int(sample_text)
            except ValueError as exc:
                raise PublicControlError(f"{path}:{line_number}: invalid sample count") from exc
            if num_samples <= 0:
                raise PublicControlError(f"{path}:{line_number}: sample count must be positive")
            if not gender:
                raise PublicControlError(f"{path}:{line_number}: empty gender")

            canonical_row = {
                "sentence_id": sentence_id,
                "audio_filename": audio_filename,
                "transcript": transcript,
                "num_samples": num_samples,
                "gender": gender,
            }
            rows.append(
                FleursRow(
                    sentence_id=sentence_id,
                    audio_filename=audio_filename,
                    transcript=transcript,
                    num_samples=num_samples,
                    gender=gender,
                    source_line=line_number,
                    metadata_row_sha256=_sha256_value(canonical_row),
                )
            )
    if not rows:
        raise PublicControlError(f"empty FLEURS metadata: {path}")
    return rows


def _group_rows(rows: Iterable[FleursRow], *, locale: str) -> dict[str, list[FleursRow]]:
    grouped: dict[str, list[FleursRow]] = {}
    audio_owners: dict[str, str] = {}
    for row in rows:
        prior_owner = audio_owners.setdefault(row.audio_filename, row.sentence_id)
        if prior_owner != row.sentence_id:
            raise PublicControlError(
                f"{locale}: audio filename {row.audio_filename!r} belongs to multiple sentence ids"
            )
        grouped.setdefault(row.sentence_id, []).append(row)

    for sentence_id, candidates in grouped.items():
        transcripts = {row.transcript for row in candidates}
        if len(transcripts) != 1:
            raise PublicControlError(
                f"{locale}: sentence id {sentence_id!r} has conflicting references"
            )
        candidates.sort(
            key=lambda row: (
                row.audio_filename,
                row.num_samples,
                row.gender,
                row.metadata_row_sha256,
            )
        )
    return grouped


def _load_catalog_entry(path: Path) -> tuple[dict[str, Any], str]:
    if not path.is_file():
        raise PublicControlError(f"missing public-dataset catalog: {path}")
    try:
        catalog = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PublicControlError(f"invalid public-dataset catalog: {path}") from exc
    entries = [
        entry
        for entry in catalog.get("datasets", [])
        if isinstance(entry, dict) and entry.get("id") == DATASET_ID
    ]
    if len(entries) != 1:
        raise PublicControlError(f"catalog must contain exactly one {DATASET_ID!r} entry")
    entry = entries[0]
    if entry.get("status") != "verified_pinned":
        raise PublicControlError("FLEURS catalog entry is not verified_pinned")
    if entry.get("license") != EXPECTED_LICENSE:
        raise PublicControlError(
            f"FLEURS license must be {EXPECTED_LICENSE}, got {entry.get('license')!r}"
        )
    revision = str(entry.get("revision") or "")
    if not _GIT_REVISION_RE.fullmatch(revision):
        raise PublicControlError("FLEURS catalog revision is not a pinned commit SHA")
    archive_sha256 = str(entry.get("archive_sha256") or "")
    if not _SHA256_RE.fullmatch(archive_sha256):
        raise PublicControlError("FLEURS catalog artifact SHA-256 is not pinned")
    purposes = set(entry.get("purpose") or [])
    required = {"asr-ko", "asr-en", "speech-translation"}
    if not required.issubset(purposes):
        raise PublicControlError("FLEURS catalog purposes do not cover this control")
    return entry, sha256_file(path)


def _expected_rows(entry: dict[str, Any], locale: str) -> int:
    key = f"{locale}.{SPLIT}"
    value = (entry.get("row_count_breakdown") or {}).get(key)
    if not isinstance(value, int) or value <= 0:
        raise PublicControlError(f"catalog lacks a positive row count for {key}")
    return value


def _ranked_shared_ids(shared_ids: Iterable[str]) -> list[str]:
    def rank(sentence_id: str) -> tuple[str, str]:
        payload = f"{SELECTION_SEED}\0{sentence_id}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest(), sentence_id

    return sorted(set(shared_ids), key=rank)


def _source_receipt(
    *,
    metadata_path: Path,
    metadata_rows: list[FleursRow],
    parquet_path: Path,
    locale: str,
) -> dict[str, Any]:
    if not parquet_path.is_file():
        raise PublicControlError(f"missing FLEURS Parquet shard: {parquet_path}")
    if parquet_path.stat().st_size <= 0:
        raise PublicControlError(f"empty FLEURS Parquet shard: {parquet_path}")
    return {
        "locale": locale,
        "split": SPLIT,
        "metadata_tsv": {
            "path": _display_path(metadata_path),
            "sha256": sha256_file(metadata_path),
            "rows": len(metadata_rows),
        },
        "audio_parquet": {
            "path": _display_path(parquet_path),
            "sha256": sha256_file(parquet_path),
            "bytes": parquet_path.stat().st_size,
            "audio_storage": "embedded_wav",
        },
    }


def _case(
    *,
    sentence_id: str,
    source_language: str,
    source_row: FleursRow,
    reference_row: FleursRow,
    source_receipt: dict[str, Any],
) -> dict[str, Any]:
    spec = LANGUAGES[source_language]
    parquet = source_receipt["audio_parquet"]
    locator_core = {
        "parquet_sha256": parquet["sha256"],
        "audio_filename": source_row.audio_filename,
        "metadata_row_sha256": source_row.metadata_row_sha256,
        "num_samples": source_row.num_samples,
        "sample_rate_hz": SAMPLE_RATE,
    }
    case = {
        "case_id": (f"fleurs-{SPLIT}-{sentence_id}-{source_language}-to-{spec['target']}"),
        "pair_id": f"fleurs-{SPLIT}-{sentence_id}",
        "sentence_id": sentence_id,
        "direction": spec["direction"],
        "source_language": source_language,
        "target_language": spec["target"],
        "source_text": source_row.transcript,
        "source_text_sha256": _sha256_text(source_row.transcript),
        "reference_text": reference_row.transcript,
        "reference_text_sha256": _sha256_text(reference_row.transcript),
        "reference_provenance": "paired_fleurs_locale_same_sentence_id",
        "audio": {
            "storage": "parquet_embedded_audio",
            "parquet_path": parquet["path"],
            "parquet_sha256": parquet["sha256"],
            "audio_filename": source_row.audio_filename,
            "num_samples": source_row.num_samples,
            "sample_rate_hz": SAMPLE_RATE,
            "duration_seconds": round(source_row.duration_seconds, 6),
            "gender": source_row.gender,
            "metadata_source_line": source_row.source_line,
            "metadata_row_sha256": source_row.metadata_row_sha256,
            "audio_locator_sha256": _sha256_value(locator_core),
            "audio_content_sha256": None,
            "audio_content_sha256_reason": (
                "WAV bytes remain embedded in the pinned Parquet shard; "
                "the parent shard and exact row locator are content-addressed"
            ),
        },
        "evidence_class": "public_reference",
        "malbit_human_verified": False,
        "training_eligible": False,
        "regression_only": True,
        "contamination_unknown": True,
    }
    case["case_sha256"] = _sha256_value(case)
    return case


def build_manifest(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    catalog_path: Path = DEFAULT_CATALOG,
) -> dict[str, Any]:
    entry, catalog_sha256 = _load_catalog_entry(catalog_path)

    grouped_by_language: dict[str, dict[str, list[FleursRow]]] = {}
    receipts: dict[str, dict[str, Any]] = {}
    for language, spec in LANGUAGES.items():
        locale = spec["locale"]
        metadata_path = _metadata_path(data_root, locale)
        parquet_path = _parquet_path(data_root, locale)
        metadata_rows = _parse_metadata(metadata_path)
        expected = _expected_rows(entry, locale)
        if len(metadata_rows) != expected:
            raise PublicControlError(
                f"{locale}.{SPLIT}: parsed {len(metadata_rows)} rows, catalog pins {expected}"
            )
        grouped_by_language[language] = _group_rows(
            metadata_rows,
            locale=locale,
        )
        receipts[language] = _source_receipt(
            metadata_path=metadata_path,
            metadata_rows=metadata_rows,
            parquet_path=parquet_path,
            locale=locale,
        )

    shared_ids = set(grouped_by_language["ko"]) & set(grouped_by_language["en"])
    ranked = _ranked_shared_ids(shared_ids)
    if len(ranked) < CASES_PER_DIRECTION:
        raise PublicControlError(
            f"need {CASES_PER_DIRECTION} shared sentence ids, found {len(ranked)}"
        )
    selected_ids = ranked[:CASES_PER_DIRECTION]

    cases: list[dict[str, Any]] = []
    for sentence_id in selected_ids:
        canonical = {
            language: grouped_by_language[language][sentence_id][0] for language in LANGUAGES
        }
        for source_language in ("ko", "en"):
            target_language = LANGUAGES[source_language]["target"]
            cases.append(
                _case(
                    sentence_id=sentence_id,
                    source_language=source_language,
                    source_row=canonical[source_language],
                    reference_row=canonical[target_language],
                    source_receipt=receipts[source_language],
                )
            )

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "manifest_id": MANIFEST_ID,
        "dataset": {
            "id": DATASET_ID,
            "provider": entry.get("provider"),
            "repository": entry.get("repository"),
            "revision": entry.get("revision"),
            "landing_url": entry.get("landing_url"),
            "license": entry.get("license"),
            "license_url": LICENSE_URL,
            "attribution": "Google FLEURS dataset (pinned source revision)",
            "catalog_path": _display_path(catalog_path),
            "catalog_sha256": catalog_sha256,
            "catalog_entry_sha256": _sha256_value(entry),
            "catalog_artifact_sha256": entry.get("archive_sha256"),
        },
        "policy": {
            "regression_only": True,
            "contamination_unknown": True,
            "training_allowed": False,
            "private_domain_certification": False,
            "release_certification": False,
            "audio_playback_required": False,
        },
        "selection": {
            "split": SPLIT,
            "seed": SELECTION_SEED,
            "algorithm": (
                "intersect sentence ids; rank by SHA256(seed + NUL + id); "
                "take first 50; for each locale choose lexicographically-first "
                "audio filename"
            ),
            "shared_sentence_ids_available": len(shared_ids),
            "selected_shared_sentence_ids": len(selected_ids),
            "selected_sentence_ids": selected_ids,
            "selected_sentence_ids_sha256": _sha256_value(selected_ids),
            "one_recording_per_language_per_sentence_id": True,
            "clips_per_direction": CASES_PER_DIRECTION,
            "total_clips": len(cases),
            "frozen_before_model_outputs": True,
        },
        "sources": receipts,
        "cases": cases,
    }
    validate_manifest(manifest)
    manifest["content_sha256"] = _sha256_value(manifest)
    return manifest


def validate_manifest(manifest: dict[str, Any]) -> None:
    policy = manifest.get("policy") or {}
    required_policy = {
        "regression_only": True,
        "contamination_unknown": True,
        "training_allowed": False,
        "private_domain_certification": False,
        "release_certification": False,
    }
    for key, expected in required_policy.items():
        if policy.get(key) is not expected:
            raise PublicControlError(f"policy {key!r} must be {expected!r}")
    dataset = manifest.get("dataset") or {}
    if dataset.get("license") != EXPECTED_LICENSE:
        raise PublicControlError("manifest license is not CC-BY-4.0")

    cases = manifest.get("cases")
    if not isinstance(cases, list):
        raise PublicControlError("manifest cases must be a list")
    direction_counts = {
        direction: sum(case.get("direction") == direction for case in cases)
        for direction in ("ko-en", "en-ko")
    }
    if direction_counts != {"ko-en": 50, "en-ko": 50}:
        raise PublicControlError(
            f"manifest must contain exactly 50 cases per direction: {direction_counts}"
        )
    case_ids = [case.get("case_id") for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise PublicControlError("manifest contains duplicate case ids")
    selected_ids = (manifest.get("selection") or {}).get("selected_sentence_ids")
    if not isinstance(selected_ids, list) or len(selected_ids) != 50:
        raise PublicControlError("manifest must freeze exactly 50 sentence ids")
    if len(selected_ids) != len(set(selected_ids)):
        raise PublicControlError("manifest selected sentence ids are not unique")
    recorded_selection_hash = (manifest.get("selection") or {}).get("selected_sentence_ids_sha256")
    if recorded_selection_hash != _sha256_value(selected_ids):
        raise PublicControlError("selected sentence-id hash does not match selection")
    by_pair: dict[str, list[dict[str, Any]]] = {}
    audio_filenames: dict[str, set[str]] = {"ko": set(), "en": set()}
    for case in cases:
        by_pair.setdefault(str(case.get("pair_id")), []).append(case)
        if case.get("training_eligible") is not False:
            raise PublicControlError("every public-control case must refuse training")
        if case.get("regression_only") is not True:
            raise PublicControlError("every case must be regression_only")
        if case.get("contamination_unknown") is not True:
            raise PublicControlError("every case must declare contamination unknown")
        audio = case.get("audio") or {}
        if not _SHA256_RE.fullmatch(str(audio.get("parquet_sha256") or "")):
            raise PublicControlError("case lacks a pinned parent Parquet hash")
        if not _SHA256_RE.fullmatch(str(audio.get("audio_locator_sha256") or "")):
            raise PublicControlError("case lacks an audio locator hash")
        if audio.get("audio_content_sha256") is not None:
            raise PublicControlError(
                "embedded audio must use its parent-shard locator, not a false WAV hash"
            )
        source_language = str(case.get("source_language"))
        audio_filename = str(audio.get("audio_filename"))
        if source_language not in audio_filenames:
            raise PublicControlError("case has an unsupported source language")
        if audio_filename in audio_filenames[source_language]:
            raise PublicControlError(
                f"source recording {audio_filename!r} was selected more than once"
            )
        audio_filenames[source_language].add(audio_filename)
        recorded_case_hash = case.get("case_sha256")
        unhashed = dict(case)
        unhashed.pop("case_sha256", None)
        if recorded_case_hash != _sha256_value(unhashed):
            raise PublicControlError("case_sha256 does not match case content")
    if len(by_pair) != 50:
        raise PublicControlError("manifest must contain exactly 50 paired ids")
    expected_pair_ids = {f"fleurs-{SPLIT}-{item}" for item in selected_ids}
    if set(by_pair) != expected_pair_ids:
        raise PublicControlError("case pairs do not exactly match the frozen selection")
    for pair_id, pair_cases in by_pair.items():
        if {case.get("direction") for case in pair_cases} != {"ko-en", "en-ko"}:
            raise PublicControlError(f"pair {pair_id!r} is not bidirectional")
        filenames = [case["audio"]["audio_filename"] for case in pair_cases]
        if len(filenames) != len(set(filenames)):
            raise PublicControlError(f"pair {pair_id!r} reused one recording across languages")


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    validate_manifest(manifest)
    expected_content_hash = _sha256_value(
        {key: value for key, value in manifest.items() if key != "content_sha256"}
    )
    if manifest.get("content_sha256") != expected_content_hash:
        raise PublicControlError("content_sha256 does not match manifest content")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(
            manifest,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    manifest = build_manifest(data_root=args.data_root, catalog_path=args.catalog)
    write_manifest(args.output, manifest)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "content_sha256": manifest["content_sha256"],
                "total_clips": manifest["selection"]["total_clips"],
                "clips_per_direction": manifest["selection"]["clips_per_direction"],
                "shared_sentence_ids_available": (
                    manifest["selection"]["shared_sentence_ids_available"]
                ),
                "regression_only": manifest["policy"]["regression_only"],
                "training_allowed": manifest["policy"]["training_allowed"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
