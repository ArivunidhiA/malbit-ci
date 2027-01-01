"""Authenticated loopback client for an app-owned persistent whisper.cpp server."""
from __future__ import annotations

import io
import json
import secrets
import sys
import time
import urllib.parse
import urllib.request
import warnings
import wave
import zlib
from typing import Any

import numpy as np

from .backend import (
    LanguageEvidence,
    WHISPER_CPP_CAPABILITIES,
    language_evidence_from_label,
    language_evidence_from_probabilities,
)
from model_access_policy import (
    real_loopback_service,
    refuse_real_model,
    standard_library_io,
)


def _require_loopback_endpoint(endpoint: str) -> None:
    parsed = urllib.parse.urlparse(endpoint)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("whisper.cpp endpoint must be unauthenticated-network-safe loopback HTTP")


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # The configured inference URL is the complete destination contract.
        return None


def _open_loopback(request: urllib.request.Request, *, timeout: float):
    _require_loopback_endpoint(request.full_url)
    # Neither inherited proxies nor a process-global opener may reroute audio.
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _RejectRedirects(),
    )
    refuse_real_model(
        "whisper.cpp", request.full_url,
        real=(
            real_loopback_service(request.full_url, 8178)
            and standard_library_io(opener.open, "urllib.request", "open")
        ),
    )
    return opener.open(request, timeout=timeout)


class WhisperCppOptionError(ValueError):
    """A decode option reached this backend that has no entry in its option
    table. Raised, never swallowed — see `_KNOWN_OPTIONS` below for why."""


class WhisperCppOptionWarning(UserWarning):
    """A decode option whisper.cpp genuinely cannot express on the wire."""


# 2026-08-06 audit (P-2): warn ONCE per process per option. These are reached
# from the decode hot path (every partial tick), so a per-call warning would
# bury the sidecar log — but staying silent is the exact defect this table
# exists to fix, so the first occurrence must always be loud.
_WARNED: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    if key in _WARNED:
        return
    _WARNED.add(key)
    # Two channels on purpose. The print is what an operator reading the
    # sidecar log actually sees, and no warnings filter (-W ignore, a library
    # resetting filters) can take it away — silence is the exact defect being
    # fixed here. The warning is the machine-readable one. It is guarded
    # because -W error would otherwise turn an ADVISORY note into a failed
    # decode in the middle of a meeting, which is a worse outcome than the
    # divergence it is describing.
    print(f"[asr] whisper.cpp: {message}")
    try:
        warnings.warn(message, WhisperCppOptionWarning, stacklevel=3)
    except Exception:
        pass


class WhisperCppBackend:
    name = "whisper.cpp"
    capabilities = WHISPER_CPP_CAPABILITIES

    # whisper.cpp's /inference may report either an ISO-639-1 code ("en"/
    # "ko") or a full language name ("english"/"korean") depending on build;
    # normalize the names this codebase branches on. Any other
    # 2-letter code (or unrecognized name) passes through unchanged.
    _LANGUAGE_NAMES = {"english": "en", "korean": "ko", "chinese": "zh"}

    # 2026-08-06 audit (P-2): the backend seam used to read exactly three of
    # the options stt.py sends (language / temperature / initial_prompt) and
    # let `**options` eat the rest, so every anti-hallucination decode guard
    # EVAPORATED the moment MALBIT_STT_ENGINE was switched to whisper.cpp —
    # no warning, no error, just a different (worse) decoder pretending to be
    # the same one. A guard that silently disappears behind a backend switch
    # is worse than no seam at all, so every option stt.py can send is now
    # accounted for BY NAME here: mapped to a real whisper.cpp form field,
    # explicitly tolerated with a reason, or warned about once. Anything not
    # in this set raises, so a guard added to stt.py later cannot quietly go
    # missing here — it fails on the first decode, in dev, not in a meeting.
    #
    # The field names and their behavior were verified empirically against a
    # real whisper.cpp 1.9.1 server (`whisper-server`, ggml-base.en, jfk.wav):
    # a poison-value probe (an unparseable value makes the server's std::stof
    # /std::stoi throw -> HTTP 500) proved which form fields it actually READS,
    # and differential decodes proved the ones that matter actually bite.
    _KNOWN_OPTIONS = frozenset({
        "language",                    # -> "language"          (exact)
        "temperature",                 # -> "temperature" (+ "temperature_inc")
        "initial_prompt",              # -> "prompt"            (exact)
        "logprob_threshold",           # -> "logprob_thold"     (exact)
        "no_speech_threshold",         # -> "no_speech_thold"   (exact)
        "condition_on_previous_text",  # -> "max_context"       (exact)
        "compression_ratio_threshold",  # inexpressible -> warn once
        "prefix",                      # inexpressible -> warn once
        "word_timestamps",             # tolerated / warn once (see below)
        "path_or_hf_repo",             # server is bound to one --model
    })

    def __init__(self, *, model: str, endpoint: str, token: str | None = None,
                 timeout_seconds: float = 20.0):
        _require_loopback_endpoint(endpoint)
        self.model = model
        self.endpoint = endpoint
        self.token = token
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def _wav(audio: np.ndarray) -> bytes:
        # Invert CanonicalPCM16.float32 and saturate filtered samples at the s16 bounds.
        pcm = np.rint(np.clip(audio, -1.0, 32767.0 / 32768.0) * 32768.0).astype("<i2").tobytes()
        output = io.BytesIO()
        with wave.open(output, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16_000)
            handle.writeframes(pcm)
        return output.getvalue()

    @staticmethod
    def _multipart(fields: dict[str, str], filename: str, payload: bytes) -> tuple[bytes, str]:
        boundary = "malbit-" + secrets.token_hex(16)
        chunks: list[bytes] = []
        for key, value in fields.items():
            chunks.extend([
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode(),
                value.encode("utf-8"), b"\r\n",
            ])
        chunks.extend([
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode(),
            b"Content-Type: audio/wav\r\n\r\n", payload, b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ])
        return b"".join(chunks), boundary

    @classmethod
    def _normalize_language(cls, raw: Any) -> str:
        value = str(raw or "").strip().lower()
        return cls._LANGUAGE_NAMES.get(value, value)

    def decode_fields(self, options: dict[str, Any]) -> dict[str, str]:
        """Translate stt.py's decode options into whisper.cpp form fields.

        Split out from transcribe() so the mapping is directly assertable in a
        test without an HTTP server standing in the way — the point of P-2 is
        that these guards are provably ON the wire, not merely "passed".
        """
        unknown = sorted(set(options) - self._KNOWN_OPTIONS)
        if unknown:
            raise WhisperCppOptionError(
                f"whisper.cpp backend has no mapping for decode option(s) {unknown}. "
                "Add an entry to WhisperCppBackend._KNOWN_OPTIONS (mapped, tolerated, "
                "or warned) rather than letting it be silently dropped."
            )

        # The server is started with one fixed --model; there is no per-request
        # model field. Passing the model this backend was built for is a no-op,
        # but asking for a DIFFERENT one is a request the server cannot honor
        # and must not appear to have honored.
        requested_model = options.get("path_or_hf_repo")
        if requested_model is not None and str(requested_model) != str(self.model):
            raise WhisperCppOptionError(
                f"whisper.cpp server is bound to model {self.model!r}; it cannot decode "
                f"with {requested_model!r} on a per-request basis."
            )

        fields: dict[str, str] = {
            # "json" only returns {"text": ...} — language and segments
            # (avg_logprob/no_speech_prob, needed by the STT confidence
            # gates) require whisper.cpp's "verbose_json" response format.
            "response_format": "verbose_json",
            # Only the separate language probe consumes the distribution.
            "no_language_probabilities": "true",
            "language": str(options.get("language") or "auto"),
        }
        fields.update(self._temperature_fields(options.get("temperature", 0.0)))

        prompt = options.get("initial_prompt")
        if prompt:
            fields["prompt"] = str(prompt)

        # Direct equivalents. whisper.cpp's logprob_thold / no_speech_thold are
        # the same quantities on the same scale as openai-whisper's
        # logprob_threshold / no_speech_threshold and drive the same
        # decoder-fail -> temperature-fallback machinery, so these carry the
        # tuned MALBIT_STT_* values across the seam intact.
        if "logprob_threshold" in options and options["logprob_threshold"] is not None:
            fields["logprob_thold"] = str(float(options["logprob_threshold"]))
        if "no_speech_threshold" in options and options["no_speech_threshold"] is not None:
            fields["no_speech_thold"] = str(float(options["no_speech_threshold"]))

        # condition_on_previous_text=False -> max_context=0. whisper.cpp has no
        # `no_context` form field (verified: the literal is absent from the
        # 1.9.1 server binary and sending it changes nothing); max_context caps
        # how many PREVIOUS-text tokens are carried into the next 30s window,
        # so 0 is an exact expression of "do not condition on previous text".
        # Verified to bite: on 66s of tiled speech, max_context=0 and the
        # default (-1, unlimited) produce materially different transcripts —
        # the default drifts ("ask not" -> "asked not"), which is precisely the
        # cross-window contamination this guard exists to stop.
        if "condition_on_previous_text" in options:
            if not options["condition_on_previous_text"]:
                fields["max_context"] = "0"

        self._note_inexpressible(options)
        return fields

    @staticmethod
    def _temperature_fields(temperature: Any) -> dict[str, str]:
        """Map mlx/openai-whisper's temperature argument onto whisper.cpp's
        (temperature, temperature_inc) pair.

        A SCALAR temperature means "no fallback ladder" — and this is a real
        divergence the old seam hid: whisper.cpp's server defaults
        temperature_inc to 0.20, so a bare temperature=0.0 still climbed the
        ladder on decoder-fail where mlx would not have. Sending an explicit
        temperature_inc=0.0 is what actually pins it greedy.

        A TUPLE ladder (0.0, 0.2, 0.4) maps onto start + step exactly when the
        rungs are evenly spaced. whisper.cpp has no upper bound on the ladder
        (it keeps climbing to 1.0), so the ladder LENGTH is not expressible —
        warned once rather than passed off as equivalent.
        """
        if isinstance(temperature, (tuple, list)):
            rungs = [float(t) for t in temperature]
            if not rungs:
                return {"temperature": "0.0", "temperature_inc": "0.0"}
            if len(rungs) == 1:
                return {"temperature": str(rungs[0]), "temperature_inc": "0.0"}
            steps = {round(b - a, 6) for a, b in zip(rungs, rungs[1:])}
            step = round(rungs[1] - rungs[0], 6)
            if len(steps) > 1 or step <= 0:
                _warn_once(
                    "temperature_ladder_shape",
                    f"whisper.cpp can only express an evenly-spaced temperature fallback "
                    f"ladder (start + increment); {tuple(rungs)!r} is approximated as "
                    f"start={rungs[0]}, increment={step}.",
                )
            _warn_once(
                "temperature_ladder_length",
                f"whisper.cpp's temperature fallback ladder has no upper bound — it climbs "
                f"to 1.0, not to this caller's last rung ({rungs[-1]}). The start "
                f"({rungs[0]}) and increment ({step}) are honored exactly.",
            )
            return {"temperature": str(rungs[0]), "temperature_inc": str(step)}
        return {"temperature": str(float(temperature)), "temperature_inc": "0.0"}

    @classmethod
    def _note_inexpressible(cls, options: dict[str, Any]) -> None:
        """Warn once for every option whisper.cpp cannot honor. These used to
        vanish into `**options`; a customer meeting decoded without them looked
        identical from the outside, which is how a hallucination guard goes
        missing with nobody able to explain why."""
        if options.get("compression_ratio_threshold") is not None:
            _warn_once(
                "compression_ratio_threshold",
                "whisper.cpp cannot express compression_ratio_threshold="
                f"{options['compression_ratio_threshold']}. Its nearest analog, "
                "entropy_thold, is a DIFFERENT quantity on a different scale and with the "
                "opposite comparison direction (fail when entropy is BELOW it, vs fail "
                "when the gzip ratio is ABOVE), so copying the number across would invert "
                "the tuning intent — MALBIT_STT_COMPRESSION_RATIO is therefore NOT applied "
                "on this backend and the server's own entropy_thold default (2.40) governs "
                "repetition-loop fallback instead.",
            )
        if options.get("prefix"):
            _warn_once(
                "prefix",
                "whisper.cpp has no decoder `prefix` field (its `prompt` is initial_prompt "
                "only), so the LocalAgreement committed-text prefix that stabilizes partial "
                "decodes is NOT applied on this backend; partials will be less stable.",
            )
        if options.get("word_timestamps"):
            _warn_once(
                "word_timestamps",
                "whisper.cpp emits per-word timings in verbose_json unconditionally, but "
                "this backend's normalized result does not surface them — a caller that "
                "asked for word_timestamps=True will not receive word times.",
            )

    def _post(self, fields: dict[str, str], audio: np.ndarray, *,
              deadline: float | None = None) -> dict[str, Any]:
        body, boundary = self._multipart(fields, "utterance.wav", self._wav(audio))
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
        timeout = self.timeout_seconds
        if deadline is not None:
            timeout = deadline - time.monotonic()
            if timeout <= 0:
                raise TimeoutError("whisper.cpp decode budget exhausted before fallback")
        with _open_loopback(request, timeout=timeout) as response:
            if response.status != 200:
                raise RuntimeError(f"whisper.cpp returned HTTP {response.status}")
            decoded = json.loads(response.read().decode("utf-8"))
        if not isinstance(decoded, dict):
            raise RuntimeError("whisper.cpp returned a non-object response")
        return decoded

    def transcribe(self, audio: np.ndarray, **options: Any) -> dict[str, Any]:
        fields = self.decode_fields(options)
        # whisper.cpp has no compression-ratio gate, so a greedy final can return a
        # repetition loop that is then dropped. Windows: ask once more with the
        # server's temperature fallback within the same decode budget.
        limit = options.get("compression_ratio_threshold")
        deadline = None
        if sys.platform == "win32" and limit is not None and fields["temperature_inc"] == "0.0":
            deadline = time.monotonic() + self.timeout_seconds
        decoded = self._post(fields, audio)
        text = decoded.get("text") or decoded.get("transcription") or ""
        if deadline is not None:
            data = str(text).encode("utf-8")
            if len(data) / len(zlib.compress(data)) > limit:
                decoded = self._post(dict(fields, temperature="0.2", temperature_inc="0.2"),
                                     audio, deadline=deadline)
                text = decoded.get("text") or decoded.get("transcription") or ""
        raw_language = decoded.get("language")
        requested = fields["language"]
        language_out = (
            self._normalize_language(raw_language) if raw_language
            else (requested if requested != "auto" else "")
        )
        # Defensive fallback: an older/non-verbose reply (or a server that
        # never populates "segments") yields the same [] as before this fix.
        raw_segments = decoded.get("segments") or []
        segments = [
            {
                "text": segment.get("text", ""),
                "avg_logprob": segment.get("avg_logprob"),
                "no_speech_prob": segment.get("no_speech_prob"),
            }
            for segment in raw_segments
            if isinstance(segment, dict)
        ]
        return {
            "text": str(text), "language": str(language_out),
            "segments": segments,
        }

    def warmup(self, model: str) -> None:
        self.transcribe(np.zeros(8_000, dtype=np.float32), language="en", temperature=0.0)

    def detect_language_probs(self, audio: np.ndarray) -> dict[str, float] | None:
        """Raw language-token distribution — the MECHANISM half of the
        constrained {ko,en} LID (2026-08-06 audit, P-2). The POLICY half (the
        argmax over only ko/en, the per-channel prior, the tiebreak margin)
        lives once in stt.py and is shared by every backend.

        whisper.cpp's verbose_json carries `language_probabilities` over all
        100 languages, and `detect_language=true` makes the server stop after
        detection instead of running a full decode, so this is a cheap LID-only
        round trip. Returns None when the reply carries no distribution (an
        English-only ggml model, or a server run with
        --no-language-probabilities), which tells the policy layer to fall back
        to the single-label mechanism instead of inventing numbers.
        """
        evidence = self.detect_language_evidence(audio)
        if evidence is None or evidence.mechanism == "single_label":
            return None
        return {
            "ko": float(evidence.ko_probability or 0.0),
            "en": float(evidence.en_probability or 0.0),
        }

    def detect_language_evidence(
        self, audio: np.ndarray
    ) -> LanguageEvidence | None:
        """Return the top raw LID label and absolute Korean/English mass.

        The detect-only reply can also carry a label without probabilities.
        Return that label directly so the caller can skip a fallback decode.
        """
        decoded = self._post({
            "response_format": "verbose_json",
            "language": "auto",
            "detect_language": "true",
        }, audio)
        evidence = language_evidence_from_probabilities(
            decoded.get("language_probabilities"), normalize_language=self._normalize_language
        )
        if evidence is not None:
            return evidence
        label = decoded.get("language")
        if not isinstance(label, str):
            return None
        return language_evidence_from_label(self._normalize_language(label))

    def detect_language(self, audio: np.ndarray) -> str:
        """Single-label LID fallback for when no distribution is available.

        Reports what the server ACTUALLY said, including a third language —
        constraining the answer to {ko, en} is the shared policy's job now, not
        this backend's. Swallowing a "ja" as "" here is what previously cost
        whisper.cpp the ko/en tiebreak entirely.
        """
        # transcribe() already normalizes decoded["language"] (full names
        # like "korean" -> "ko") via _normalize_language, so this only needs
        # to read that already-mapped value back off the result.
        result = self.transcribe(audio, language=None, temperature=0.0)
        return str(result.get("language") or "")
