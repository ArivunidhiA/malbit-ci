"""Process isolation for the mutable development checkout's MLX backend."""

from __future__ import annotations

import contextlib
import contextvars
import multiprocessing
import os
import pickle
import socket
import struct
import threading
from time import monotonic

from asr.backend import MLX_WHISPER_CAPABILITIES

_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
_RESTART_COOLDOWN_SECONDS = 2.0
_FINAL_SCOPE = contextvars.ContextVar("local_mlx_final_scope", default=None)


class DeadlineStream:
    """Each operation shares one absolute deadline, including short reads."""

    def __init__(self, stream, seconds):
        self.stream = stream
        self.deadline = monotonic() + seconds

    def _remaining(self):
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("local MLX deadline")
        self.stream.settimeout(remaining)

    def recv(self, count):
        self._remaining()
        return self.stream.recv(count)

    def sendall(self, data):
        self._remaining()
        self.stream.sendall(data)


def _send(stream, message):
    # Both endpoints are private inherited descriptors of local Python
    # processes. This protocol is never exposed to a listening socket.
    payload = pickle.dumps(message, protocol=5)
    if len(payload) > _MAX_MESSAGE_BYTES:
        raise ValueError("local MLX request or response exceeded its byte limit")
    stream.sendall(struct.pack("!I", len(payload)))
    stream.sendall(payload)


def _receive(stream):
    def read_exact(size):
        buffer = bytearray()
        while len(buffer) < size:
            chunk = stream.recv(min(size - len(buffer), 256 * 1024))
            if not chunk:
                raise EOFError("local MLX worker disconnected")
            buffer.extend(chunk)
        return buffer

    size = struct.unpack("!I", read_exact(4))[0]
    if not 0 < size <= _MAX_MESSAGE_BYTES:
        raise ValueError("local MLX message size is invalid")
    return pickle.loads(read_exact(size))


def _serve(stream, model, glossary_terms, hotword_terms):
    parent = multiprocessing.parent_process()
    if parent is not None:
        def exit_with_parent():
            parent.join()
            os._exit(0)

        threading.Thread(target=exit_with_parent, daemon=True).start()

    from asr.mlx_backend import MlxWhisperBackend
    import asr_glossary_bias as glossary
    import asr_hotword_bias as bias

    with stream, contextlib.ExitStack() as scope:
        backend = MlxWhisperBackend(model)
        if glossary_terms is not None:
            glossary.install_glossary_bias(None, terms=glossary_terms)
        if hotword_terms is not None:
            bias.install_hotword_bias(terms=hotword_terms)
        operations = {
            "warmup": backend.warmup,
            "transcribe": backend.transcribe,
            "transcribe_auto": backend.transcribe_auto,
            "frontier": backend.transcribe_attention_frontier,
            "language": backend.detect_language_evidence,
        }
        previous_token = None
        while True:
            try:
                operation, args, options, final_token, meeting, speaker = _receive(stream)
            except EOFError:
                return
            if final_token != previous_token:
                scope.close()
                if final_token is not None:
                    scope.enter_context(backend.final_decode_scope())
                previous_token = final_token
            try:
                with bias.activate_meeting_hotword_context(meeting):
                    speaker_scope = contextlib.nullcontext() if speaker is None else bias.speaker_conditioned_bias(
                        speaker.terms, bias=speaker.bias,
                        allow_interior_entry=speaker.allow_interior_entry,
                    )
                    with speaker_scope:
                        result = operations[operation](*args, **options)
                _send(stream, (True, result))
            except Exception as exc:
                _send(stream, (False, f"{type(exc).__name__}: {exc}"))


class LocalMlxProcess:
    name = "mlx-whisper"
    capabilities = MLX_WHISPER_CAPABILITIES

    def __init__(self, model, glossary_terms, hotword_terms):
        self.model = model
        self._configuration = glossary_terms, hotword_terms
        self._process = None
        self._stream = None
        self._lock = threading.RLock()
        self._scope_id = 0
        self._retry_at = 0.0

    def _start_locked(self):
        parent, child = socket.socketpair()
        process = multiprocessing.get_context("spawn").Process(
            target=_serve, args=(child, self.model, *self._configuration), daemon=True,
            name="malbit-local-mlx",
        )
        try:
            process.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self._process = process
        self._stream = parent
        print(f"[stt] local MLX worker started (pid {process.pid})", flush=True)

    def _close_locked(self):
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        if self._process is not None:
            process = self._process
            if process.is_alive():
                process.terminate()
                process.join(timeout=0.5)
            if process.is_alive():
                process.kill()
                process.join(timeout=1)
            if process.is_alive():
                raise ConnectionError("local MLX worker retirement is still pending")
            process.join()
            process.close()
            self._process = None

    @contextlib.contextmanager
    def final_decode_scope(self):
        with self._lock:
            self._scope_id += 1
            context_token = _FINAL_SCOPE.set(self._scope_id)
            try:
                yield
            finally:
                _FINAL_SCOPE.reset(context_token)

    def _request(self, operation, *args, **options):
        import asr_hotword_bias as bias

        request = (operation, args, options, _FINAL_SCOPE.get(),
                   bias.current_meeting_hotword_context(), bias.current_speaker_hotword_context())
        with self._lock:
            if self._stream is None and monotonic() < self._retry_at:
                raise ConnectionError("local MLX worker is cooling down; capture remains available")
            try:
                if self._stream is None:
                    if self._process is not None:
                        self._close_locked()
                    self._start_locked()
                stream = DeadlineStream(self._stream, 45 if operation == "warmup" else 12)
                _send(stream, request)
                ok, result = _receive(stream)
            except (OSError, EOFError, ValueError, pickle.UnpicklingError) as exc:
                try:
                    self._close_locked()
                finally:
                    self._retry_at = monotonic() + _RESTART_COOLDOWN_SECONDS
                raise ConnectionError("local MLX worker failed; capture remains available") from exc
        if not ok:
            raise RuntimeError(result)
        return result

    def warmup(self, model):
        self._request("warmup", model)

    def transcribe(self, audio, **options):
        return self._request("transcribe", audio, **options)

    def transcribe_auto(self, audio, allowed_langs, prior=None, **options):
        return self._request("transcribe_auto", audio, allowed_langs, prior, **options)

    def transcribe_attention_frontier(self, audio, **options):
        return self._request("frontier", audio, **options)

    def detect_language_evidence(self, audio):
        return self._request("language", audio)

    def detect_language_probs(self, audio):
        evidence = self.detect_language_evidence(audio)
        if evidence is None:
            return None
        return {"ko": evidence.ko_probability, "en": evidence.en_probability}

    def detect_language(self, _audio):
        return None
