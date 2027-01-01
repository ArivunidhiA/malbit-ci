"""Launcher-owned process paths, separate from user preferences."""

from dataclasses import dataclass, field, fields
from functools import lru_cache
import json
import os

if os.name == "nt":
    # `os.open` is text mode here unless the process says otherwise: `\n` lands as
    # `\r\n` and 0x1a ends a read. Every sidecar process imports this module
    # before it opens a file.
    import ctypes

    if ctypes.CDLL("ucrtbase")._set_fmode(os.O_BINARY):
        raise OSError("cannot select binary file mode")


@dataclass(frozen=True, slots=True)
class StartupTransport:
    ws_port: int = 8765
    ollama_port: int | None = None
    sidecar_token: str = field(default="", repr=False)
    recordings_dir: str | None = None
    application_support_dir: str | None = None


@dataclass(frozen=True, slots=True)
class StartupModels:
    asr_backend: str | None = None
    asr_digest: str = "unknown"
    asr_model: str | None = None
    llm_digest: str = "unknown"
    llm_model: str | None = None


@dataclass(frozen=True, slots=True)
class StartupContext:
    resource_dir: str | None = None
    base_glossary_dir: str | None = None
    glossary_override_dir: str | None = None
    meeting_memory_path: str | None = None
    speech_draft_bin: str | None = None
    resource_monitor_bin: str | None = None
    ollama_restart_signal: str | None = None
    ollama_broker_socket: str | None = None
    transport: StartupTransport = field(default_factory=StartupTransport)
    models: StartupModels = field(default_factory=StartupModels)
    isolate_owner_data: bool = False
    defer_live_notes: bool = False
    session_v3_mirror: bool = False
    streaming_directions: tuple[str, ...] = ()
    storage_profile: str | None = None
    storage_key_file: str | None = field(default=None, repr=False)
    dual_capture: bool = True
    auto_summary: bool = True
    diarization_enabled: bool | None = None
    extra_origins: tuple[str, ...] = ()
    translation_engine: str | None = None
    generator_build: str = "development-source"
    app_version: str = "0.1.0"
    draft_policy: str = "final_whisper"


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Invalid startup context")
        result[key] = value
    return result


def _path(value):
    if value is None:
        return None
    if isinstance(value, list):
        maximum = 65535 if os.name == "nt" else 255
        if any(type(unit) is not int or not 0 <= unit <= maximum for unit in value):
            raise ValueError("Invalid startup context")
        if os.name == "nt":
            value = b"".join(unit.to_bytes(2, "little") for unit in value).decode(
                "utf-16-le", errors="surrogatepass"
            )
        else:
            value = os.fsdecode(bytes(value))
    if not isinstance(value, str) or "\0" in value:
        raise ValueError("Invalid startup context")
    os.fsencode(value)
    return value


@lru_cache(maxsize=8)
def parse_startup_context(raw: str) -> StartupContext:
    try:
        value = json.loads(raw, object_pairs_hook=_object)
        names = {field.name for field in fields(StartupContext)}
        if not isinstance(value, dict) or value.keys() - names:
            raise ValueError("Invalid startup context")
        transport = value.pop("transport", {})
        transport_names = {field.name for field in fields(StartupTransport)}
        if not isinstance(transport, dict) or transport.keys() - transport_names:
            raise ValueError("Invalid startup context")
        port = transport.get("ws_port", 8765)
        token = transport.get("sidecar_token", "")
        ollama_port = transport.get("ollama_port")
        if ollama_port is not None and (type(ollama_port) is not int or not 1 <= ollama_port <= 65535):
            raise ValueError("Invalid startup context")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid startup context")
        if not isinstance(token, str) or "\0" in token:
            raise ValueError("Invalid startup context")
        token.encode("utf-8")
        models = value.pop("models", {})
        model_names = {field.name for field in fields(StartupModels)}
        if not isinstance(models, dict) or models.keys() - model_names:
            raise ValueError("Invalid startup context")
        asr_model = _path(models.pop("asr_model", None))
        asr_backend = models.pop("asr_backend", None)
        if asr_backend not in (None, "mlx-whisper", "whisper.cpp"):
            raise ValueError("Invalid startup context")
        for name, identity in models.items():
            if identity is None and name == "llm_model":
                continue
            if not isinstance(identity, str) or "\0" in identity:
                raise ValueError("Invalid startup context")
            identity.encode("utf-8")
            if name in ("asr_digest", "llm_digest") and identity.strip().lower() in (
                "", "missing", "unknown"
            ):
                # The launcher's "no pinned digest" placeholder is explicit
                # unknown authority; every consumer sees one spelling.
                models[name] = "unknown"
        dual_capture = value.pop("dual_capture", True)
        auto_summary = value.pop("auto_summary", True)
        isolate_owner_data = value.pop("isolate_owner_data", False)
        defer_live_notes = value.pop("defer_live_notes", False)
        if type(defer_live_notes) is not bool or (defer_live_notes and not isolate_owner_data):
            raise ValueError("Invalid startup context")
        directions = value.pop("streaming_directions", [])
        if not isinstance(directions, list) or any(
            direction not in ("en-ko", "ko-en") for direction in directions
        ):
            raise ValueError("Invalid startup context")
        storage_profile = value.pop("storage_profile", None)
        if storage_profile not in (None, "plaintext", "encrypted"):
            raise ValueError("Invalid startup context")
        session_v3_mirror = value.pop("session_v3_mirror", False)
        if any(type(flag) is not bool for flag in (
            dual_capture, auto_summary, isolate_owner_data, session_v3_mirror
        )):
            raise ValueError("Invalid startup context")
        diarization_enabled = value.pop("diarization_enabled", None)
        if diarization_enabled is not None and type(diarization_enabled) is not bool:
            raise ValueError("Invalid startup context")
        origins = value.pop("extra_origins", [])
        if not isinstance(origins, list) or any(
            not isinstance(origin, str) or not origin.strip() or "\0" in origin
            for origin in origins
        ):
            raise ValueError("Invalid startup context")
        translation_engine = value.pop("translation_engine", None)
        if translation_engine not in (None, "quality", "fast", "mock"):
            raise ValueError("Invalid startup context")
        generator_build = value.pop("generator_build", "development-source")
        app_version = value.pop("app_version", "0.1.0")
        draft_policy = value.pop("draft_policy", "final_whisper")
        if draft_policy not in ("final_whisper", "apple_final_whisper", "legacy", "alignatt"):
            raise ValueError("Invalid startup context")
        for identity in (generator_build, app_version):
            if not isinstance(identity, str) or not identity or "\0" in identity:
                raise ValueError("Invalid startup context")
            identity.encode("utf-8")
        return StartupContext(
            **{name: _path(path) for name, path in value.items()},
            transport=StartupTransport(
                ws_port=port, ollama_port=ollama_port, sidecar_token=token,
                recordings_dir=_path(transport.get("recordings_dir")),
                application_support_dir=_path(transport.get("application_support_dir")),
            ),
            models=StartupModels(asr_backend=asr_backend, asr_model=asr_model, **models),
            isolate_owner_data=isolate_owner_data,
            defer_live_notes=defer_live_notes,
            session_v3_mirror=session_v3_mirror,
            streaming_directions=tuple(directions),
            storage_profile=storage_profile,
            dual_capture=dual_capture,
            auto_summary=auto_summary,
            diarization_enabled=diarization_enabled,
            extra_origins=tuple(origin.strip() for origin in origins),
            translation_engine=translation_engine,
            generator_build=generator_build,
            app_version=app_version,
            draft_policy=draft_policy,
        )
    except (ValueError, TypeError, UnicodeError, OverflowError):
        raise ValueError("Invalid startup context") from None


def get_startup_context() -> StartupContext:
    raw = os.environ.get("MALBIT_STARTUP_CONTEXT")
    return StartupContext() if raw is None else parse_startup_context(raw)



def ollama_endpoint(default: str = "http://127.0.0.1:11434") -> str:
    port = get_startup_context().transport.ollama_port
    return default if port is None else f"http://127.0.0.1:{port}"
