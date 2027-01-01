"""Typed local preferences. Launcher transport and model authority stay separate."""

from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import stat
from startup_context import get_startup_context
from typing import Literal

from platform_paths import (
    application_data_root,
    refuse_isolated_owner_glossary,
    refuse_isolated_owner_path,
)

_PROPERTIES = json.loads(
    Path(__file__).with_name("malbit-config.schema.json").read_text(encoding="utf-8")
)["properties"]


@dataclass(frozen=True, slots=True)
class MalbitConfig:
    data_dir: str | None
    source_lang: Literal["auto", "ko", "en"]
    target_lang: Literal["ko", "en"]
    compute_backend: Literal["auto", "mlx-whisper", "whisper.cpp"]
    asr_model: str | None
    llm_model: str
    llm_backend: Literal["ollama", "ct2"]
    vad_sensitivity: float
    aec_enabled: bool
    diarization_enabled: bool
    include_my_voice: bool
    hud_opacity: float
    auto_detect_meetings: bool
    glossary_path: str | None
    debug_telemetry: bool
    hardware_profile: Literal[
        "auto", "apple_18gb", "apple_32gb_plus", "win_6gb_vram", "win_gpu_12gb", "cpu_fallback"
    ]


def config_path() -> str:
    return os.environ.get("MALBIT_CONFIG_PATH") or str(application_data_root() / "config.json")


def _valid(value, spec):
    kind = spec["type"]
    if value is None:
        return kind == ["string", "null"]
    if kind == "boolean":
        return type(value) is bool
    if kind == "number":
        return type(value) in (int, float) and spec["minimum"] <= value <= spec["maximum"]
    return type(value) is str and len(value) >= spec.get("minLength", 0) and (
        "enum" not in spec or value in spec["enum"]
    )


def _legacy_values(raw):
    values = {
        "llm_model": raw.get("MALBIT_TRANSLATION_MODEL"),
        "source_lang": raw.get("MALBIT_PRIMARY_LANG"),
        "glossary_path": raw.get("MALBIT_GLOSSARY_OVERRIDE_DIR"),
    }
    for field, key in (
        ("diarization_enabled", "MALBIT_DIARIZE"),
        ("debug_telemetry", "MALBIT_DEBUG"),
    ):
        value = raw.get(key)
        if value in ("0", "1"):
            values[field] = value == "1"
    for key in ("MALBIT_ECHO_GATE", "MALBIT_MIC_VPIO"):
        value = raw.get(key)
        if type(value) is bool or value in ("0", "1"):
            values["aec_enabled"] = value is True or value == "1"
            break
    try:
        threshold = float(raw.get("MALBIT_VAD_SILERO_THRESHOLD"))
    except (ValueError, TypeError, OverflowError):
        pass
    else:
        if math.isfinite(threshold):
            values["vad_sensitivity"] = min(1.0, max(0.0, 1.0 - threshold / 0.6))
    return values


def _normalize(raw):
    values = _legacy_values(raw)
    values.update({key: value for key, value in raw.items() if key in _PROPERTIES})
    return MalbitConfig(**{
        key: values[key] if key in values and _valid(values[key], spec) else spec["default"]
        for key, spec in _PROPERTIES.items()
    })


@lru_cache(maxsize=16)
def _read(path, _identity):
    try:
        with path.open(encoding="utf-8") as stream:
            refuse_isolated_owner_glossary(stream)
            raw = json.load(stream)
    except (OSError, ValueError, RecursionError):
        raw = {}
    return _normalize(raw if isinstance(raw, dict) else {})


_DEFAULTS = _normalize({})


def get_config() -> MalbitConfig:
    path = Path(config_path())
    try:
        info = path.stat()
    except OSError:
        return _DEFAULTS
    if not stat.S_ISREG(info.st_mode):
        return _DEFAULTS
    return _read(path, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))


def selected_llm_model() -> str:
    if os.environ.get("MALBIT_PRODUCTION") == "1":
        return get_startup_context().models.llm_model or _DEFAULTS.llm_model
    return get_config().llm_model


def translation_engine() -> str:
    if os.environ.get("MALBIT_PRODUCTION") == "1":
        return "quality"
    return get_startup_context().translation_engine or (
        "fast" if get_config().llm_backend == "ct2" else "quality"
    )


def diarization_enabled() -> bool:
    if os.environ.get("MALBIT_PRODUCTION") != "1":
        override = get_startup_context().diarization_enabled
        if override is not None:
            return override
    return get_config().diarization_enabled


def glossary_override() -> str | None:
    path = get_config().glossary_path or get_startup_context().glossary_override_dir
    if path:
        try:
            refuse_isolated_owner_path(path)
        except OSError:
            return None
    return path
