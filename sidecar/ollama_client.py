"""One bounded Ollama client, because none of them were bounded.

2026-08-06 [omitted] (T-2). Every `ollama.Client(host=...)` in this codebase was
constructed without a `timeout`, and the installed client declares
`timeout: Any = None`, which it hands straight to `httpx` — unbounded. So a
wedged or thinking-forever model did not fail a post-job; it hung it, with no
deadline anywhere and no test asserting one (a repo-wide grep for "timeout"
across the minutes/open-items/summarize/post-job suites found nothing).

The live translation path had its own stall detection, so this was mostly
invisible: it bites the POST-JOBS, which run unattended after a meeting is
sealed, where a hang means the user never gets their minutes and nothing ever
says why.

## Choosing the numbers

`connect` is short (5 s). Ollama is on loopback: if it is not accepting
connections in five seconds it is not running, and a fast, clear failure is
what the circuit breaker and the "Ollama down" banner are built on.

`read` is deliberately generous (default 300 s). A minutes extraction over a
long transcript legitimately takes minutes on an 8B model on battery, and a
read timeout that fires on a slow-but-working generation would turn a healthy
meeting into a failed one — a far worse outcome than the hang it was meant to
prevent. This is a DEADLINE, not a latency budget: it exists so a wedged
request eventually loses, not to make a slow one fast.

Startup probes pass their own short read deadline.
"""
from __future__ import annotations

from startup_context import get_startup_context

import math
import socket
import sys
import threading
import weakref
from urllib.parse import urlsplit

from model_access_policy import real_loopback_service, refuse_real_model
from network_observer import require_local_model

DEFAULT_READ_TIMEOUT_SEC = 300.0
DEFAULT_CONNECT_TIMEOUT_SEC = 5.0
MAX_CONTEXT_TOKENS = 8192


def timeout(*, read_timeout_seconds: float | None = None):
    """An httpx.Timeout with a short connect and a generous read.

    Falls back to a plain float if httpx is unavailable for any reason —
    a coarse bound is still infinitely better than none.
    """
    requested = DEFAULT_READ_TIMEOUT_SEC if read_timeout_seconds is None else float(read_timeout_seconds)
    read = max(0.001, requested) if math.isfinite(requested) else DEFAULT_READ_TIMEOUT_SEC
    try:
        import httpx

        return httpx.Timeout(read, connect=min(DEFAULT_CONNECT_TIMEOUT_SEC, read))
    except Exception:                            # pragma: no cover - defensive
        return read


class _AbortTracker:
    """Remember every connection one client opens so a cancel can really end it.

    Closing an httpx client only releases its descriptors.  A reader blocked in
    recv() on another thread is not woken by that on every platform, and a
    request still connecting when the close lands finishes on a connection the
    pool no longer knows about.  Either way Ollama keeps generating for a request
    nobody is waiting for and holds one of its parallel slots.  `shutdown()`
    sends the FIN (so Ollama cancels the generation) and wakes the reader, and
    `aborted` makes a connection that opens afterwards [omitted] at once.
    """

    def __init__(self, backend):
        self._backend = backend
        self._lock = threading.Lock()
        self._streams = weakref.WeakSet()
        self.aborted = False

    def connect_tcp(self, *args, **kwargs):
        return self._track(self._backend.connect_tcp(*args, **kwargs))

    def connect_unix_socket(self, *args, **kwargs):
        return self._track(self._backend.connect_unix_socket(*args, **kwargs))

    def sleep(self, seconds):
        return self._backend.sleep(seconds)

    def _track(self, stream):
        with self._lock:
            if not self.aborted:
                self._streams.add(stream)
                return stream
        _shutdown_stream(stream)
        try:
            stream.close()
        except Exception:
            pass
        raise ConnectionError("Ollama request aborted before its connection opened")

    def abort(self):
        with self._lock:
            self.aborted = True
            streams = list(self._streams)
        for stream in streams:
            _shutdown_stream(stream)


def _shutdown_stream(stream) -> None:
    try:
        channel = stream.get_extra_info("socket")
        if channel is not None:
            channel.shutdown(socket.SHUT_RDWR)
    except Exception:
        pass


def _track_connections(sdk_client) -> None:
    """Route the SDK's connections through an `_AbortTracker` (best effort: a
    client built any other way is still closed by `abort`, just less promptly).
    HTTPTransport exposes no backend option; `_pool` is the same seam
    ollama_broker_transport already relies on."""
    try:
        http = sdk_client._client
        pool = http._transport._pool
        tracker = _AbortTracker(pool._network_backend)
        pool._network_backend = tracker
        http._malbit_abort_tracker = tracker
    except Exception:
        pass


def abort(client) -> None:
    """End `client`'s in-flight requests now: shut their sockets so the server
    sees the disconnect and the blocked worker threads wake, then close it.
    The client is unusable afterwards; callers build a fresh one."""
    inner = getattr(client, "_client", None)
    tracker = getattr(inner, "_malbit_abort_tracker", None)
    if tracker is not None:
        try:
            tracker.abort()
        except Exception:
            pass
    close = getattr(inner, "close", None) or getattr(client, "close", None)
    if callable(close):
        close()


class _GuardedClient:
    """Delay the test refusal until real I/O, so fakes can replace the client.

    Many unit tests construct ``OllamaTranslator`` and then inject a fake
    ``translator.client``.  Refusing construction would reject those safe
    tests.  A subprocess that actually calls the real client still fails before
    the first socket operation.
    """

    _IO_METHODS = frozenset({
        "chat", "generate", "list", "ps", "show", "pull", "push", "create",
        "copy", "delete", "embed", "embeddings", "web_search", "web_fetch",
    })

    def __init__(self, inner, host: str, *, real_client: bool = True):
        self._inner = inner
        self._host = host
        self._real_target = real_client and real_loopback_service(host, 11434)

    def version(self):
        """GET /api/version: the cheapest "is the server answering" probe."""
        refuse_real_model("Ollama", self._host, real=self._real_target)
        return self._inner._request_raw("GET", "/api/version").json()

    def __getattr__(self, name):
        value = getattr(self._inner, name)
        if name not in self._IO_METHODS or not callable(value):
            return value

        def guarded(*args, **kwargs):
            if name in {"web_search", "web_fetch"}:
                raise ValueError("Ollama cloud web requests are disabled")
            model = args[0] if args else kwargs.get("model")
            if isinstance(model, str):
                require_local_model(model)
            if name in {"chat", "generate"}:
                options = kwargs.get("options") or {}
                if hasattr(options, "model_dump"):
                    options = options.model_dump(exclude_none=True)
                options = dict(options)
                if sys.platform == "darwin":
                    # Shorter prefill batches let captions start during minutes
                    # extraction. Different sizes would reload the shared runner.
                    options["num_batch"] = 64
                requested = options.get("num_ctx", MAX_CONTEXT_TOKENS)
                options["num_ctx"] = min(MAX_CONTEXT_TOKENS, max(1, int(requested or MAX_CONTEXT_TOKENS)))
                kwargs["options"] = options
            refuse_real_model("Ollama", self._host, real=self._real_target)
            return value(*args, **kwargs)

        return guarded


def client(host: str, *, read_timeout_seconds: float | None = None):
    """A bounded `ollama.Client` for `host`. Use this, never the bare
    constructor: an unbounded client is how a post-job hangs forever."""
    try:
        endpoint = urlsplit(host)
        local = (
            endpoint.scheme == "http"
            and endpoint.hostname in {"127.0.0.1", "localhost", "::1"}
            and endpoint.username is None
            and endpoint.password is None
            and endpoint.port is not None
        )
    except ValueError:
        local = False
    if not local:
        raise ValueError("Ollama endpoint must be loopback-only")
    if endpoint.hostname == "localhost":
        host = f"http://127.0.0.1:{endpoint.port}"

    import ollama

    constructor = ollama.Client
    # Unit tests replace the public constructor with an in-memory fake while
    # deliberately retaining the production host string. The endpoint alone
    # cannot distinguish that safe seam from a real socket; bind the refusal
    # to the genuine Ollama SDK constructor as well. A real constructor on the
    # well-known port remains fail-closed before its first I/O call.
    real_client = (
        getattr(constructor, "__name__", None) == "Client"
        and str(getattr(constructor, "__module__", "")).startswith("ollama")
    )
    transport = {}
    # The native strict launch explicitly requires its authenticated broker.
    if real_client and sys.platform == "darwin":
        from ollama_broker_transport import OwnedBrokerTransport, broker_required

        if broker_required():
            transport["transport"] = OwnedBrokerTransport(
                host, get_startup_context().ollama_broker_socket
            )
    sdk_client = constructor(host=host, timeout=timeout(
        read_timeout_seconds=read_timeout_seconds
    ), follow_redirects=False, trust_env=False, **transport)
    if real_client:
        _track_connections(sdk_client)
    return _GuardedClient(sdk_client, host, real_client=real_client)


def startup_probe_client(current, host: str, *, read_timeout_seconds: float):
    """Return ``(client, owned)`` for one bounded startup probe.

    Production translators hold a ``_GuardedClient`` configured for normal
    generation deadlines.  Startup needs a much shorter bound, so it gets a
    disposable client.  Tests commonly inject an in-memory fake after
    construction; retain that explicit seam instead of silently replacing it.
    """
    if isinstance(current, _GuardedClient):
        return client(host, read_timeout_seconds=read_timeout_seconds), True
    return current, False
