#!/usr/bin/env python3
"""Run and score the frozen 50+50 FLEURS regression control.

The control is a public catastrophic-drift canary, not manufacturing-domain
proof and not release certification. The pure runner accepts injected audio,
ASR, and MT functions so its evidence contract can be tested without decoding
audio or loading a model. The CLI's ``run`` command is the only model-execution
path and requires ``--execute-models`` explicitly.

Examples (all paths remain local):

    python eval/run_fleurs_public_control.py validate
    python eval/run_fleurs_public_control.py score --results results.json
    python eval/run_fleurs_public_control.py compare \
        --baseline baseline.json --candidate candidate.json
    python eval/run_fleurs_public_control.py run --execute-models \
        --asr-identity mlx-whisper:<pinned-id> \
        --mt-identity ollama:<pinned-id> --output results.json

The real run needs ``pyarrow`` to resolve the WAV bytes embedded in the pinned
Parquet shards. This module never installs it and never downloads a model.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping

import jiwer
import sacrebleu

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.build_fleurs_public_control import (
    DEFAULT_OUTPUT as DEFAULT_MANIFEST,
    PublicControlError,
    sha256_file,
    validate_manifest,
)


SIDECAR = ROOT / "sidecar"
RESULT_SCHEMA_VERSION = 1
REPORT_SCHEMA_VERSION = 1
EXPECTED_CASES = 100

# Development canary thresholds only. They catch broad forgetting/runtime
# drift; they are not promotion bars and cannot certify accuracy.
CHRF_DROP_CANARY = 2.0
ASR_ERROR_RISE_CANARY = 0.02


class ControlRunError(ValueError):
    """The run cannot proceed without weakening the frozen-control contract."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )


def _sha256_value(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _chrf(hypotheses: list[str], references: list[str]) -> float:
    if not hypotheses:
        return 0.0
    return round(sacrebleu.corpus_chrf(hypotheses, [references], word_order=2).score, 4)


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ControlRunError(f"invalid control manifest: {path}") from exc
    validate_manifest(manifest)
    recorded = manifest.get("content_sha256")
    unhashed = {key: value for key, value in manifest.items() if key != "content_sha256"}
    if recorded != _sha256_value(unhashed):
        raise ControlRunError("control manifest content_sha256 does not match")
    return manifest


def _case_index(manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    cases = manifest.get("cases")
    if not isinstance(cases, list) or len(cases) != EXPECTED_CASES:
        raise ControlRunError("control manifest must contain exactly 100 cases")
    return {str(case["case_id"]): case for case in cases}


def _stage_result(
    function: Callable[..., str],
    *args: Any,
) -> dict[str, Any]:
    started = time.monotonic()
    try:
        text = str(function(*args) or "").strip()
        if not text:
            raise RuntimeError("stage returned blank text")
        return {
            "status": "ok",
            "text": text,
            "latency_ms": round((time.monotonic() - started) * 1000.0, 3),
            "error": None,
        }
    except Exception as exc:
        return {
            "status": "error",
            "text": "",
            "latency_ms": round((time.monotonic() - started) * 1000.0, 3),
            "error": {"type": type(exc).__name__, "message": str(exc)[:300]},
        }


def run_control(
    manifest: dict[str, Any],
    *,
    resolve_audio: Callable[[dict[str, Any]], Any],
    transcribe: Callable[[Any, str], str],
    translate: Callable[[str, str], str],
    validate_translation: Callable[[str, str, str], list[str] | tuple[str, ...]],
    run_label: str,
    asr_identity: str,
    mt_identity: str,
) -> dict[str, Any]:
    """Execute all frozen cases through ASR, clean MT, and end-to-end MT.

    Every case produces a row even when audio resolution or a model stage
    fails. Empty hypotheses remain in the scoring denominator, so a crash can
    never improve a score by silently shrinking the sample.
    """
    validate_manifest(manifest)
    if not all(str(value).strip() for value in (run_label, asr_identity, mt_identity)):
        raise ControlRunError("run label and both model identities are required")

    rows: list[dict[str, Any]] = []
    for case in manifest["cases"]:
        try:
            audio = resolve_audio(case)
            audio_error = None
        except Exception as exc:
            audio = None
            audio_error = {
                "type": type(exc).__name__,
                "message": str(exc)[:300],
            }
        if audio_error is None:
            asr = _stage_result(transcribe, audio, str(case["source_language"]))
        else:
            asr = {
                "status": "error",
                "text": "",
                "latency_ms": 0.0,
                "error": audio_error,
            }
        clean_mt = _stage_result(translate, str(case["source_text"]), str(case["direction"]))
        e2e = (
            _stage_result(translate, asr["text"], str(case["direction"]))
            if asr["status"] == "ok"
            else {
                "status": "blocked",
                "text": "",
                "latency_ms": 0.0,
                "error": {"type": "ASRUnavailable", "message": "ASR stage failed"},
            }
        )
        for stage, source in ((clean_mt, case["source_text"]), (e2e, asr["text"])):
            stage["validator_failures"] = (
                sorted(
                    set(validate_translation(str(source), stage["text"], str(case["direction"])))
                )
                if stage["status"] == "ok"
                else []
            )
        rows.append(
            {
                "case_id": case["case_id"],
                "case_sha256": case["case_sha256"],
                "direction": case["direction"],
                "source_language": case["source_language"],
                "source_text_sha256": case["source_text_sha256"],
                "reference_text_sha256": case["reference_text_sha256"],
                "asr": asr,
                "clean_mt": clean_mt,
                "e2e": e2e,
            }
        )

    bundle: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "control_manifest_id": manifest["manifest_id"],
        "control_content_sha256": manifest["content_sha256"],
        "run_label": run_label,
        "model_identity": {"asr": asr_identity, "mt": mt_identity},
        "evidence_policy": {
            "regression_only": True,
            "contamination_unknown": True,
            "training_allowed": False,
            "private_domain_certification": False,
            "release_certification": False,
        },
        "rows": rows,
    }
    bundle["content_sha256"] = _sha256_value(bundle)
    validate_result_bundle(manifest, bundle)
    return bundle


def validate_result_bundle(
    manifest: Mapping[str, Any],
    bundle: Mapping[str, Any],
) -> None:
    if bundle.get("schema_version") != RESULT_SCHEMA_VERSION:
        raise ControlRunError("unsupported result schema")
    if bundle.get("control_manifest_id") != manifest.get("manifest_id"):
        raise ControlRunError("result bundle names a different control manifest")
    if bundle.get("control_content_sha256") != manifest.get("content_sha256"):
        raise ControlRunError("result bundle is not bound to this frozen control")
    policy = bundle.get("evidence_policy") or {}
    required_policy = {
        "regression_only": True,
        "contamination_unknown": True,
        "training_allowed": False,
        "private_domain_certification": False,
        "release_certification": False,
    }
    if any(policy.get(key) is not value for key, value in required_policy.items()):
        raise ControlRunError("result bundle weakens the public-control policy")
    identities = bundle.get("model_identity") or {}
    if not str(identities.get("asr") or "").strip() or not str(identities.get("mt") or "").strip():
        raise ControlRunError("result bundle lacks explicit model identities")

    expected = _case_index(manifest)
    rows = bundle.get("rows")
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ControlRunError("result bundle must retain all 100 cases")
    observed_ids = [str(row.get("case_id")) for row in rows]
    if len(observed_ids) != len(set(observed_ids)) or set(observed_ids) != set(expected):
        raise ControlRunError("result case ids do not exactly match the frozen control")
    for row in rows:
        case = expected[str(row["case_id"])]
        for key in (
            "case_sha256",
            "direction",
            "source_language",
            "source_text_sha256",
            "reference_text_sha256",
        ):
            if row.get(key) != case.get(key):
                raise ControlRunError(f"{row['case_id']}: frozen field {key} drifted")
        for stage_name in ("asr", "clean_mt", "e2e"):
            stage = row.get(stage_name)
            if not isinstance(stage, dict):
                raise ControlRunError(f"{row['case_id']}: missing {stage_name} result")
            allowed = {"ok", "error"} if stage_name != "e2e" else {"ok", "error", "blocked"}
            if stage.get("status") not in allowed:
                raise ControlRunError(f"{row['case_id']}: invalid {stage_name} status")
            if stage.get("status") == "ok" and not str(stage.get("text") or "").strip():
                raise ControlRunError(f"{row['case_id']}: ok {stage_name} is blank")
            if stage.get("status") != "ok" and str(stage.get("text") or "").strip():
                raise ControlRunError(f"{row['case_id']}: failed {stage_name} has text")

    recorded_hash = bundle.get("content_sha256")
    unhashed = {key: value for key, value in bundle.items() if key != "content_sha256"}
    if recorded_hash != _sha256_value(unhashed):
        raise ControlRunError("result bundle content_sha256 does not match")


def score_bundle(
    manifest: Mapping[str, Any],
    bundle: Mapping[str, Any],
) -> dict[str, Any]:
    validate_result_bundle(manifest, bundle)
    cases = _case_index(manifest)
    rows = bundle["rows"]

    ko_refs: list[str] = []
    ko_hyps: list[str] = []
    en_refs: list[str] = []
    en_hyps: list[str] = []
    clean_by_direction = {
        "ko-en": ([], []),
        "en-ko": ([], []),
    }
    e2e_by_direction = {
        "ko-en": ([], []),
        "en-ko": ([], []),
    }
    stage_errors = Counter()
    validator_failures = Counter()
    latencies: dict[str, list[float]] = {
        "asr": [],
        "clean_mt": [],
        "e2e": [],
    }
    for row in rows:
        case = cases[row["case_id"]]
        source = str(case["source_text"])
        reference = str(case["reference_text"])
        asr_text = str(row["asr"].get("text") or "")
        if case["source_language"] == "ko":
            ko_refs.append(source)
            ko_hyps.append(asr_text)
        else:
            en_refs.append(source)
            en_hyps.append(asr_text)
        direction = str(case["direction"])
        clean_by_direction[direction][0].append(str(row["clean_mt"].get("text") or ""))
        clean_by_direction[direction][1].append(reference)
        e2e_by_direction[direction][0].append(str(row["e2e"].get("text") or ""))
        e2e_by_direction[direction][1].append(reference)
        for stage_name in latencies:
            stage = row[stage_name]
            if stage["status"] != "ok":
                stage_errors[stage_name] += 1
            else:
                latencies[stage_name].append(float(stage["latency_ms"]))
            for failure in stage.get("validator_failures") or []:
                validator_failures[str(failure)] += 1

    clean_all_hyps = sum((clean_by_direction[key][0] for key in ("ko-en", "en-ko")), [])
    clean_all_refs = sum((clean_by_direction[key][1] for key in ("ko-en", "en-ko")), [])
    e2e_all_hyps = sum((e2e_by_direction[key][0] for key in ("ko-en", "en-ko")), [])
    e2e_all_refs = sum((e2e_by_direction[key][1] for key in ("ko-en", "en-ko")), [])
    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "run_label": bundle["run_label"],
        "control_manifest_id": manifest["manifest_id"],
        "control_content_sha256": manifest["content_sha256"],
        "result_content_sha256": bundle["content_sha256"],
        "model_identity": bundle["model_identity"],
        "evidence_class": "public_regression_control",
        "certification": {
            "private_domain": False,
            "release": False,
            "training": False,
            "contamination_unknown": True,
        },
        "coverage": {
            "expected_cases": len(cases),
            "observed_cases": len(rows),
            "stage_error_counts": dict(sorted(stage_errors.items())),
        },
        "asr": {
            "ko_cer": round(jiwer.cer(ko_refs, ko_hyps), 6),
            "en_wer": round(jiwer.wer(en_refs, en_hyps), 6),
        },
        "clean_mt": {
            "chrf": _chrf(clean_all_hyps, clean_all_refs),
            "chrf_ko_en": _chrf(*clean_by_direction["ko-en"]),
            "chrf_en_ko": _chrf(*clean_by_direction["en-ko"]),
        },
        "e2e": {
            "chrf": _chrf(e2e_all_hyps, e2e_all_refs),
            "chrf_ko_en": _chrf(*e2e_by_direction["ko-en"]),
            "chrf_en_ko": _chrf(*e2e_by_direction["en-ko"]),
        },
        "validator_failure_counts": dict(sorted(validator_failures.items())),
        "latency_ms": {
            stage: {
                "p50": (round(statistics.median(values), 3) if values else None),
                "p95": (round(_percentile(values, 0.95), 3) if values else None),
            }
            for stage, values in latencies.items()
        },
    }
    report["content_sha256"] = _sha256_value(report)
    return report


def compare_reports(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    for name, report in (("baseline", baseline), ("candidate", candidate)):
        recorded_hash = report.get("content_sha256")
        unhashed = {key: value for key, value in report.items() if key != "content_sha256"}
        if recorded_hash != _sha256_value(unhashed):
            raise ControlRunError(f"{name} report content_sha256 does not match")
        certification = report.get("certification") or {}
        if (
            certification.get("private_domain") is not False
            or certification.get("release") is not False
            or certification.get("training") is not False
            or certification.get("contamination_unknown") is not True
        ):
            raise ControlRunError(f"{name} report weakens the control scope")
    for key in ("control_manifest_id", "control_content_sha256"):
        if baseline.get(key) != candidate.get(key):
            raise ControlRunError("reports are not bound to the same frozen control")
    deltas = {
        "asr_ko_cer": round(candidate["asr"]["ko_cer"] - baseline["asr"]["ko_cer"], 6),
        "asr_en_wer": round(candidate["asr"]["en_wer"] - baseline["asr"]["en_wer"], 6),
        "clean_mt_chrf": round(candidate["clean_mt"]["chrf"] - baseline["clean_mt"]["chrf"], 4),
        "e2e_chrf": round(candidate["e2e"]["chrf"] - baseline["e2e"]["chrf"], 4),
    }
    base_errors = sum(baseline["coverage"]["stage_error_counts"].values())
    candidate_errors = sum(candidate["coverage"]["stage_error_counts"].values())
    triggers = []
    if candidate_errors > base_errors:
        triggers.append("runtime_error_count_increased")
    if deltas["asr_ko_cer"] > ASR_ERROR_RISE_CANARY:
        triggers.append("ko_cer_increased_over_canary")
    if deltas["asr_en_wer"] > ASR_ERROR_RISE_CANARY:
        triggers.append("en_wer_increased_over_canary")
    if deltas["clean_mt_chrf"] < -CHRF_DROP_CANARY:
        triggers.append("clean_mt_chrf_dropped_over_canary")
    if deltas["e2e_chrf"] < -CHRF_DROP_CANARY:
        triggers.append("e2e_chrf_dropped_over_canary")
    result = {
        "schema_version": 1,
        "control_manifest_id": baseline["control_manifest_id"],
        "control_content_sha256": baseline["control_content_sha256"],
        "baseline_run": baseline["run_label"],
        "candidate_run": candidate["run_label"],
        "deltas": deltas,
        "development_canary": {
            "triggered": bool(triggers),
            "triggers": triggers,
            "thresholds": {
                "chrf_drop_points": CHRF_DROP_CANARY,
                "asr_error_absolute_rise": ASR_ERROR_RISE_CANARY,
            },
        },
        "decision_scope": (
            "catastrophic-drift development canary only; not domain proof, "
            "training evidence, release certification, or a promotion decision"
        ),
    }
    result["content_sha256"] = _sha256_value(result)
    return result


class ParquetAudioResolver:
    """Resolve manifest-bound embedded WAV bytes without writing or playing them."""

    def __init__(self, manifest: Mapping[str, Any]):
        try:
            import pyarrow.parquet as parquet
        except ImportError as exc:
            raise ControlRunError(
                "real FLEURS execution requires local pyarrow; it was not installed automatically"
            ) from exc
        self._parquet = parquet
        self._cache: dict[tuple[str, str], bytes] = {}
        requested: dict[tuple[str, str], set[str]] = {}
        for case in manifest["cases"]:
            spec = case["audio"]
            path = Path(spec["parquet_path"])
            if not path.is_absolute():
                path = ROOT / path
            key = (str(path), str(spec["parquet_sha256"]))
            requested.setdefault(key, set()).add(str(spec["audio_filename"]))
        for (path_text, expected_digest), filenames in requested.items():
            path = Path(path_text)
            if sha256_file(path) != expected_digest:
                raise ControlRunError(f"Parquet digest mismatch: {path}")
            self._index_audio_bytes(path, expected_digest=expected_digest, wanted=filenames)

    def __call__(self, case: dict[str, Any]):
        import numpy as np
        import soundfile as sf

        audio_spec = case["audio"]
        path = Path(audio_spec["parquet_path"])
        if not path.is_absolute():
            path = ROOT / path
        expected_digest = str(audio_spec["parquet_sha256"])
        filename = str(audio_spec["audio_filename"])
        cache_key = (expected_digest, filename)
        payload = self._cache.get(cache_key)
        if payload is None:
            raise ControlRunError(f"audio row not found in pinned Parquet: {filename}")
        samples, rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
        if int(rate) != int(audio_spec["sample_rate_hz"]):
            raise ControlRunError(f"unexpected sample rate for {filename}: {rate}")
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim == 2:
            samples = samples.mean(axis=1, dtype=np.float32)
        if samples.ndim != 1 or len(samples) != int(audio_spec["num_samples"]):
            raise ControlRunError(f"sample count mismatch for {filename}")
        return samples

    def _index_audio_bytes(
        self,
        path: Path,
        *,
        expected_digest: str,
        wanted: set[str],
    ) -> None:
        remaining = set(wanted)
        parquet_file = self._parquet.ParquetFile(path)
        for batch in parquet_file.iter_batches(columns=["audio"], batch_size=128):
            for item in batch.column(0).to_pylist():
                if not isinstance(item, dict):
                    continue
                item_path = str(item.get("path") or "")
                filename = Path(item_path).name
                if filename not in remaining:
                    continue
                payload = item.get("bytes")
                if not isinstance(payload, (bytes, bytearray)):
                    raise ControlRunError(f"embedded WAV is missing for {filename}")
                self._cache[(expected_digest, filename)] = bytes(payload)
                remaining.discard(filename)
            if not remaining:
                return
        if remaining:
            raise ControlRunError(f"{len(remaining)} selected audio row(s) not found in {path}")


def _real_callbacks():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["MALBIT_ALLOW_MODEL_DOWNLOAD"] = "0"
    if str(SIDECAR) not in sys.path:
        sys.path.insert(0, str(SIDECAR))
    from stt import StreamingSTT
    from terminology import TerminologyEngine
    from translate import build_translator, validate_translation_output

    terms = TerminologyEngine()
    stt = StreamingSTT(term_engine=terms)
    translator = build_translator(terms, os.environ.get("MALBIT_TRANSLATE_ENGINE", "quality"))

    def transcribe(audio, language: str) -> str:
        result = stt.decode_with_forced_language(audio, language, term_engine=terms)
        if result is None:
            raise RuntimeError("production forced-language ASR rejected the clip")
        return result[0]

    return transcribe, translator.translate, validate_translation_output


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ControlRunError(f"invalid JSON: {path}") from exc


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate")

    score_parser = subparsers.add_parser("score")
    score_parser.add_argument("--results", type=Path, required=True)
    score_parser.add_argument("--output", type=Path)

    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--baseline", type=Path, required=True)
    compare_parser.add_argument("--candidate", type=Path, required=True)
    compare_parser.add_argument("--output", type=Path)

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--execute-models", action="store_true")
    run_parser.add_argument("--run-label", required=True)
    run_parser.add_argument("--asr-identity", required=True)
    run_parser.add_argument("--mt-identity", required=True)
    run_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    if args.command == "validate":
        print(
            json.dumps(
                {
                    "status": "valid",
                    "manifest_id": manifest["manifest_id"],
                    "content_sha256": manifest["content_sha256"],
                    "cases": len(manifest["cases"]),
                    "scope": "public regression control only",
                },
                indent=2,
            )
        )
        return 0
    if args.command == "score":
        report = score_bundle(manifest, _read_json(args.results))
        if args.output:
            _write_json(args.output, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if args.command == "compare":
        comparison = compare_reports(_read_json(args.baseline), _read_json(args.candidate))
        if args.output:
            _write_json(args.output, comparison)
        print(json.dumps(comparison, ensure_ascii=False, indent=2))
        return int(comparison["development_canary"]["triggered"])
    if not args.execute_models:
        raise ControlRunError("run requires explicit --execute-models")
    resolve_audio = ParquetAudioResolver(manifest)
    transcribe, translate, validate_translation = _real_callbacks()
    bundle = run_control(
        manifest,
        resolve_audio=resolve_audio,
        transcribe=transcribe,
        translate=translate,
        validate_translation=validate_translation,
        run_label=args.run_label,
        asr_identity=args.asr_identity,
        mt_identity=args.mt_identity,
    )
    _write_json(args.output, bundle)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "content_sha256": bundle["content_sha256"],
                "cases": len(bundle["rows"]),
                "scope": "public regression control only",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ControlRunError, PublicControlError) as exc:
        print(f"[fleurs-control] {exc}", file=sys.stderr)
        raise SystemExit(2)
