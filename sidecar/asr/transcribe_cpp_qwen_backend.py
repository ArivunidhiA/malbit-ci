"""Experimental transcribe.cpp adapter for Qwen3-ASR-0.6B.

This is intentionally a staged subprocess seam, not a shipped backend. It
requires an explicit feature flag in ``build_backend`` and refuses unpinned
model bytes. No downloader, fallback, or network path exists here.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any
import wave

import numpy as np

from model_access_policy import refuse_real_model, standard_library_io
from .backend import TRANSCRIBE_CPP_QWEN_CAPABILITIES


class TranscribeCppPreflightError(RuntimeError):
    pass


class TranscribeCppQwenBackend:
    name = "transcribe.cpp-qwen3-asr"
    capabilities = TRANSCRIBE_CPP_QWEN_CAPABILITIES
    _KNOWN_OPTIONS = frozenset({
        "language", "temperature", "initial_prompt", "prefix",
        "word_timestamps", "logprob_threshold", "no_speech_threshold",
        "compression_ratio_threshold", "condition_on_previous_text",
        "path_or_hf_repo",
    })

    def __init__(self, *, model: str, binary: str, manifest: str | None = None,
                 timeout_seconds: float = 30.0):
        self.model = str(Path(model).expanduser())
        self.binary = str(Path(binary).expanduser()) if binary else ""
        self.manifest = str(Path(manifest).expanduser()) if manifest else str(
            Path(__file__).resolve().parents[2]
            / "packaging/experimental-models/qwen3-asr-0.6b-transcribe-cpp.json"
        )
        self.timeout_seconds = timeout_seconds
        self._preflight()

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _preflight(self) -> None:
        binary = Path(self.binary)
        model = Path(self.model)
        manifest = Path(self.manifest)
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise TranscribeCppPreflightError(
                "MALBIT_TRANSCRIBE_CPP_BINARY must name an executable transcribe-cli"
            )
        if not model.is_file():
            raise TranscribeCppPreflightError(
                "MALBIT_STT_MODEL must name a local Qwen3-ASR GGUF; automatic download is disabled"
            )
        try:
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise TranscribeCppPreflightError(
                f"Qwen3-ASR experimental manifest is unreadable: {manifest}"
            ) from error
        if metadata.get("backend") != self.name or metadata.get("release_eligible") is not False:
            raise TranscribeCppPreflightError(
                "Qwen3-ASR manifest must identify the staged backend and remain release_eligible=false"
            )
        artifact = metadata.get("artifact") if isinstance(metadata, dict) else None
        expected = artifact.get("sha256") if isinstance(artifact, dict) else None
        if not isinstance(expected, str) or len(expected) != 64 or any(
            ch not in "0123456789abcdefABCDEF" for ch in expected
        ):
            raise TranscribeCppPreflightError(
                "Qwen3-ASR GGUF digest is not pinned; compute SHA-256 after provisioning "
                "and update the experimental manifest before enabling the backend"
            )
        actual = self._sha256(model)
        if actual.lower() != expected.lower():
            raise TranscribeCppPreflightError(
                f"Qwen3-ASR GGUF digest mismatch: expected {expected.lower()}, got {actual}"
            )

    @staticmethod
    def _wav(audio: np.ndarray) -> bytes:
        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        output = io.BytesIO()
        with wave.open(output, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16_000)
            handle.writeframes(pcm)
        return output.getvalue()

    def prepare_options(self, options: dict[str, Any]) -> dict[str, Any]:
        """Select only behavior transcribe.cpp's Qwen family actually offers.

        The model auto-detects language internally. Its current family
        contract has no prompts, decoder prefix, confidence, timestamps,
        translation, or native streaming, so Malbit must not pretend those
        Whisper options were honored.
        """
        unknown = sorted(set(options) - self._KNOWN_OPTIONS)
        if unknown:
            raise ValueError(f"unsupported transcribe.cpp option(s): {unknown}")
        requested_model = options.get("path_or_hf_repo")
        if requested_model is not None and str(requested_model) != self.model:
            raise ValueError(
                f"transcribe.cpp adapter is bound to {self.model!r}, not {requested_model!r}"
            )
        return {}

    @staticmethod
    def _parse_stdout(stdout: str) -> tuple[str, str]:
        value = stdout.strip()
        if not value:
            return "", ""
        try:
            decoded = json.loads(value)
        except ValueError:
            decoded = None
        if isinstance(decoded, dict):
            return str(decoded.get("text") or "").strip(), str(
                decoded.get("language") or "").strip().lower()
        # transcribe-cli writes diagnostics to stderr; stdout is transcript.
        text = value
        language = "ko" if any("가" <= char <= "힣" for char in text) else "en"
        return text, language

    def transcribe(self, audio: np.ndarray, **options: Any) -> dict[str, Any]:
        self.prepare_options(options)
        # M-65: conftest's monkeypatches cannot cross a subprocess boundary.
        # Refuse immediately before the genuine runner could load either the
        # binary or GGUF. Tests that inject an in-memory `subprocess.run` fake
        # remain valid and never touch real weights.
        refuse_real_model(
            "transcribe.cpp Qwen3-ASR",
            f"{self.binary} -m {self.model}",
            real=standard_library_io(subprocess.run, "subprocess", "run"),
        )
        fd, audio_path = tempfile.mkstemp(prefix="malbit-qwen-", suffix=".wav")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(self._wav(audio))
                handle.flush()
                os.fsync(handle.fileno())
            completed = subprocess.run(
                [self.binary, "-m", self.model, audio_path],
                check=False, capture_output=True, text=True,
                timeout=self.timeout_seconds,
            )
            if completed.returncode != 0:
                detail = completed.stderr.strip()[-500:]
                raise RuntimeError(
                    f"transcribe.cpp exited {completed.returncode}: {detail or 'no diagnostic'}"
                )
            text, language = self._parse_stdout(completed.stdout)
            return {"text": text, "language": language, "segments": []}
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"transcribe.cpp exceeded {self.timeout_seconds:.1f}s utterance timeout"
            ) from error
        finally:
            try:
                os.unlink(audio_path)
            except OSError:
                pass

    def warmup(self, model: str) -> None:
        if str(model) != self.model:
            raise TranscribeCppPreflightError("warmup model differs from the pinned model")
        self.transcribe(np.zeros(8_000, dtype=np.float32))

    def detect_language_probs(self, audio: np.ndarray) -> None:
        del audio
        return None

    def detect_language_evidence(self, audio: np.ndarray) -> None:
        # The staged CLI exposes neither logits nor a cheap LID-only label.
        del audio
        return None

    def detect_language(self, audio: np.ndarray) -> None:
        # The current CLI auto-detects while decoding but does not expose a
        # cheap LID-only API. Returning None lets Malbit's shared script/prior
        # policy resolve the language from the final result without a duplicate
        # full decode.
        del audio
        return None
