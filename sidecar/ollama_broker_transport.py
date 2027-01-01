"""Strict macOS SDK transport through the current parent [omitted]'s broker."""
from __future__ import annotations

import array
from contextlib import contextmanager
import os
import selectors
import socket
import threading
import sys

import httpcore
import httpx
from httpcore._backends.sync import SyncStream

import generated_protocol
from ipc_transport import require_current_user_peer, private_socket_identity
from startup_context import get_startup_context


_CONTROL_FD_ENV = "MALBIT_OLLAMA_BROKER_CONTROL_FD"
_control = None


def broker_required():
    return _control is not None or _CONTROL_FD_ENV in os.environ


def install_control_from_env():
    """Adopt the launcher-owned endpoint before starting sidecar code."""
    global _control
    value = os.environ.get(_CONTROL_FD_ENV)
    # Pathname mode is mandatory but has no inherited descriptor to adopt.
    if value is None or value == "pathname":
        return
    # Child processes must still require a broker after this process adopts
    # the descriptor. Only this process can use the inherited endpoint.
    os.environ[_CONTROL_FD_ENV] = "pathname"
    try:
        fd = int(value)
        if sys.platform != "darwin" or fd < 3 or str(fd) != value or _control is not None:
            raise ValueError("invalid control descriptor")
        channel = socket.socket(fileno=fd)
        try:
            channel.set_inheritable(False)
            if channel.family != socket.AF_UNIX or channel.type != socket.SOCK_STREAM:
                raise ValueError("invalid control socket")
            _control = _Control(channel, os.getppid())
        except Exception:
            channel.close()
            raise
    except (OSError, ValueError) as error:
        raise RuntimeError("Ollama broker control unavailable") from error


class _Control:
    def __init__(self, channel, parent):
        self.channel = channel
        self.parent = parent
        self.lock = threading.Lock()
        self.prove(channel)

    def prove(self, stream):
        require_current_user_peer(stream)
        if self.parent <= 1 or os.getppid() != self.parent or stream.getsockopt(0, 2) != self.parent:
            raise httpcore.ConnectError("Ollama broker is not the live parent")

    def open(self, timeout):
        timeout = min(timeout, 3.0) if timeout is not None else 3.0
        if not self.lock.acquire(timeout=timeout):
            raise httpcore.ConnectTimeout("Ollama broker control busy")
        descriptors = []
        try:
            channel = self.channel
            self.prove(channel)
            channel.settimeout(timeout)
            channel.sendall(generated_protocol.encode_ollama_broker_open())
            ints = array.array("i")
            marker, ancillary, flags, _ = channel.recvmsg(1, socket.CMSG_SPACE(4 * ints.itemsize))
            malformed = bool(flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC))
            for level, kind, data in ancillary:
                if (level, kind) != (socket.SOL_SOCKET, socket.SCM_RIGHTS):
                    malformed = True
                    continue
                count = len(data) - len(data) % ints.itemsize
                if count != len(data):
                    malformed = True
                ints = array.array("i")
                ints.frombytes(data[:count])
                descriptors.extend(ints)
            if malformed:
                raise httpcore.ConnectError("Ollama broker descriptor refused")
            if generated_protocol.decode_ollama_broker_reply(marker, len(descriptors)) == "refuse_stream":
                raise _BrokerBusy("Ollama broker refused connection")
            fd = descriptors.pop()
            try:
                os.set_inheritable(fd, False)
                stream = socket.socket(fileno=fd)
            except Exception:
                os.close(fd)
                raise
            try:
                if stream.family != socket.AF_UNIX or stream.type != socket.SOCK_STREAM:
                    raise httpcore.ConnectError("Ollama broker descriptor refused")
                result = _ParentStream(SyncStream(stream), self.parent)
                result.prove()
                return result
            except Exception:
                stream.close()
                raise
        except _BrokerBusy:
            raise
        except (generated_protocol.ProtocolSurfaceError, httpcore.ConnectError, OSError) as error:
            # An interrupted exchange cannot be resumed: a late right belongs
            # to the previous request. Keep the installed control closed.
            self.channel.close()
            raise httpcore.ConnectError("Ollama broker control failed") from error
        finally:
            for fd in descriptors:
                os.close(fd)
            self.lock.release()


class _BrokerBusy(httpcore.ConnectError):
    pass


class _ParentStream(httpcore.NetworkStream):
    def __init__(self, inner, parent):
        self._inner = inner
        self._parent = parent
        self._socket_lock = threading.Lock()
        self._active_io = 0
        self._closing = False

    def prove(self):
        # Darwin sys/un.h: SOL_LOCAL=0, LOCAL_PEERPID=2. This authenticates
        # the connected peer; pathname checks alone cannot exclude same UID.
        try:
            channel = self._inner.get_extra_info("socket")
            require_current_user_peer(channel)
            peer = channel.getsockopt(0, 2)
        except (AttributeError, OSError) as error:
            raise httpcore.ConnectError("Ollama broker peer unavailable") from error
        if sys.platform != "darwin" or self._parent <= 1 or (
            os.getppid() != self._parent or peer != self._parent
        ):
            raise httpcore.ConnectError("Ollama broker is not the live parent")

    @contextmanager
    def _using_socket(self):
        with self._socket_lock:
            if self._closing:
                raise httpcore.NetworkError("Ollama broker stream is closed")
            self._active_io += 1
        try:
            yield
        finally:
            with self._socket_lock:
                self._active_io -= 1
                if self._closing and not self._active_io:
                    self._inner.close()

    def read(self, max_bytes, timeout=None):
        with self._using_socket():
            return self._inner.read(max_bytes, timeout)

    def write(self, buffer, timeout=None):
        # The same connected stream is retained between proof and bytes.
        with self._using_socket():
            self.prove()
            return self._inner.write(buffer, timeout)

    def close(self):
        with self._socket_lock:
            if self._closing:
                return
            self._closing = True
            # Wake Darwin's blocked I/O before releasing its descriptor.
            # Reusing the descriptor before that I/O unwinds can strand it.
            channel = self._inner.get_extra_info("socket")
            if channel is not None:
                try:
                    channel.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            if not self._active_io:
                self._inner.close()

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        raise httpcore.ConnectError("Ollama broker requires local HTTP")

    def get_extra_info(self, info):
        return self._inner.get_extra_info(info)


class _ParentBackend(httpcore.NetworkBackend):
    def __init__(self, path, parent):
        self._path = path
        self._parent = parent
        self._backend = httpcore.SyncBackend()

    def connect_tcp(self, host, port, timeout=None, local_address=None,
                    socket_options=None):
        raise httpcore.ConnectError("Ollama broker forbids TCP fallback")

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        if path != self._path:
            raise httpcore.ConnectError("Ollama broker socket changed")
        if _control is not None:
            return _control.open(timeout)
        try:
            identity = private_socket_identity(path)
        except OSError as error:
            raise httpcore.ConnectError("Ollama broker requires a private socket") from error
        inner = self._backend.connect_unix_socket(path, timeout, socket_options)
        stream = _ParentStream(inner, self._parent)
        try:
            if private_socket_identity(path) != identity:
                raise httpcore.ConnectError("Ollama broker socket changed during connect")
            stream.prove()
        except OSError as error:
            stream.close()
            raise httpcore.ConnectError("Ollama broker private socket became unavailable") from error
        except Exception:
            stream.close()
            raise
        return stream


def _relay_worker_stream(local, upstream, revoked):
    remote = upstream.get_extra_info("socket")
    try:
        local.settimeout(2)
        with selectors.DefaultSelector() as ready:
            ready.register(local, selectors.EVENT_READ)
            ready.register(remote, selectors.EVENT_READ)
            while not revoked.is_set():
                for key, _ in ready.select(timeout=0.25):
                    if revoked.is_set():
                        return
                    if key.fileobj is local:
                        data = local.recv(65536)
                        if not data:
                            return
                        upstream.write(data, timeout=2)
                    else:
                        data = upstream.read(65536, timeout=2)
                        if not data:
                            return
                        local.sendall(data)
    except (OSError, httpcore.NetworkError, httpcore.TimeoutException):
        pass
    finally:
        local.close()
        upstream.close()


def _serve_worker_control(channel, backend, endpoint):
    revoked = threading.Event()
    workers = []
    try:
        while channel.recv(1) == generated_protocol.encode_ollama_broker_open():
            workers = [worker for worker in workers if worker.is_alive()]
            try:
                if len(workers) >= 4:
                    raise _BrokerBusy("managed worker connection limit")
                upstream = backend.connect_unix_socket(endpoint, timeout=2)
            except (OSError, httpcore.NetworkError, httpcore.TimeoutException):
                channel.sendall(generated_protocol.encode_ollama_broker_refusal())
                continue
            try:
                local, child = socket.socketpair()
            except BaseException:
                upstream.close()
                raise
            with child:
                try:
                    worker = threading.Thread(
                        target=_relay_worker_stream, args=(local, upstream, revoked),
                        name="ollama-worker-stream", daemon=True,
                    )
                    worker.start()
                except BaseException:
                    local.close()
                    upstream.close()
                    raise
                workers.append(worker)
                channel.sendmsg([b"S"], [
                    (socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [child.fileno()]))
                ])
    except OSError:
        pass
    finally:
        revoked.set()
        channel.close()
        for worker in workers:
            worker.join()


def _private_pathname(path):
    return (
        isinstance(path, str)
        and os.path.isabs(path)
        and os.path.normpath(path) == path
        and len(os.fsencode(path)) <= 103
    )


@contextmanager
def worker_broker_options():
    """Delegate through the sidecar's existing broker to one managed child."""
    if not broker_required():
        yield {}
        return
    if sys.platform != "darwin":
        raise RuntimeError("Managed worker broker requires macOS")
    endpoint = "inherited-control" if _control is not None else get_startup_context().ollama_broker_socket
    if _control is None and not _private_pathname(endpoint):
        raise RuntimeError("Managed worker broker requires an authenticated upstream")
    backend = _ParentBackend(endpoint, os.getppid())
    parent, child = socket.socketpair()
    with child:
        try:
            thread = threading.Thread(
                target=_serve_worker_control, args=(parent, backend, endpoint),
                name="ollama-worker-control", daemon=True,
            )
            thread.start()
        except BaseException:
            parent.close()
            raise
        try:
            yield {
                "env": {**os.environ, _CONTROL_FD_ENV: str(child.fileno())},
                "pass_fds": (child.fileno(),),
            }
        except BaseException:
            try:
                parent.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            raise


class OwnedBrokerTransport(httpx.HTTPTransport):
    """Reuse HTTPX's pinned adapter and HTTP parser with an authenticated pool.

    HTTPTransport [omitted]s not expose network_backend; its sole private seam here
    is _pool. Installed-SDK/real-UDS tests exercise the inherited adapter.
    """

    def __init__(self, host, socket_path):
        url = httpx.URL(host)
        self._origin = (url.raw_scheme, url.raw_host, url.port)
        valid_path = _private_pathname(socket_path)
        endpoint = "inherited-control" if _control is not None else socket_path
        self._valid = (
            sys.platform == "darwin"
            and (_control is not None or valid_path)
            and url.raw_scheme == b"http"
            and url.raw_host in (b"127.0.0.1", b"localhost", b"::1")
            and url.port is not None and 1024 < url.port <= 65535
            and url.port != 11434
            and not url.username and not url.password
        )
        self._pool = httpcore.ConnectionPool(
            uds=endpoint or "", network_backend=_ParentBackend(
                endpoint, os.getppid()
            ), retries=0, http1=True, http2=False,
        )

    def handle_request(self, request):
        origin = (request.url.raw_scheme, request.url.raw_host, request.url.port)
        if not self._valid or origin != self._origin:
            raise httpx.ConnectError("Ollama broker configuration required", request=request)
        return super().handle_request(request)
