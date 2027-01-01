"""Durable, per-session fence between artifact producers and destructive purge.

The process-local condition closes the admission/drain race.  The SQLite
tombstone closes restart/manual-worker replay: once a purge owns a session,
no later producer may recreate artifacts for that identity even if deletion
itself must be retried.
"""
from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import sqlite3
import stat
import threading
import time
import traceback
from dataclasses import dataclass, field

from platform_paths import application_data_root


class SessionPurged(RuntimeError):
    """Artifact production is forbidden for this durable session identity."""


class SessionWorkBusy(RuntimeError):
    """A purge could not drain admitted producers within its fixed bound."""


@dataclass
class ProducerLease:
    """One admitted writer, optionally retained for an object's lifetime."""

    session_id: str
    _lock_handle: object | None = None
    _close_guard: object = field(default_factory=threading.RLock, init=False, repr=False, compare=False)
    _close_error: BaseException | None = field(default=None, init=False, repr=False, compare=False)

    def close(self) -> None:
        with self._close_guard:
            if self._close_error is not None:
                raise self._close_error
            handle = self._lock_handle
            if handle is None:
                return
            try:
                _retire_lock(handle, owner=self)
            except BaseException as error:
                self._close_error = error
                raise
            self._lock_handle = None
            with _CV:
                remaining = _ACTIVE.get(self.session_id, 0) - 1
                if remaining > 0:
                    _ACTIVE[self.session_id] = remaining
                else:
                    _ACTIVE.pop(self.session_id, None)
                _CV.notify_all()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


@dataclass
class PurgeLease:
    session_id: str
    _lock_handle: object | None = None
    _identity_value: str = ""
    committed: bool = False
    _close_guard: object = field(default_factory=threading.RLock, init=False, repr=False, compare=False)
    _close_error: BaseException | None = field(default=None, init=False, repr=False, compare=False)
    _closing: bool = field(default=False, init=False, repr=False, compare=False)

    def _require_open(self) -> None:
        if self._lock_handle is None or self._close_error is not None or self._closing:
            raise ValueError("purge lease is closed or its retirement is uncertain")

    def commit(self) -> None:
        """Publish the durable fence after the caller revalidates its plan."""
        with self._close_guard:
            self._require_open()
            self._commit_open()

    def _commit_open(self) -> None:
        if os.name == "nt":  # same marker store as the multi-session path
            _commit_purges_open((self,))
            return
        connection = _connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT 1 FROM purged_sessions WHERE identity=?",
                (self._identity_value,),
            ).fetchone()
            if existing is None:
                row_count = int(connection.execute(
                    "SELECT COUNT(*) FROM purged_sessions"
                ).fetchone()[0])
                page_count = int(connection.execute(
                    "PRAGMA page_count"
                ).fetchone()[0])
                page_size = int(connection.execute(
                    "PRAGMA page_size"
                ).fetchone()[0])
                if (
                    row_count >= TOMBSTONE_MAX_ROWS
                    or page_count * page_size >= TOMBSTONE_MAX_BYTES
                ):
                    raise SessionWorkBusy(
                        "purge tombstone store reached its bounded capacity"
                    )
            _publish_marker(self._identity_value)
            connection.execute(
                "INSERT OR IGNORE INTO purged_sessions(identity,purged_at) "
                "VALUES(?,?)",
                (self._identity_value, time.time()),
            )
            _commit_sqlite(connection)
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                connection.rollback()
            raise
        finally:
            connection.close()
        self.committed = True

    def close(self) -> None:
        with self._close_guard:
            if self._close_error is not None:
                raise self._close_error
            handle = self._lock_handle
            if handle is None:
                return
            self._closing = True
            try:
                if isinstance(handle, _SharedExclusiveLock):
                    handle.release()
                else:
                    _retire_lock(handle, owner=self)
            except BaseException as error:
                self._close_error = error
                _retain_retirement(handle, self, error)
                raise
            self._lock_handle = None
            with _CV:
                _BLOCKED.discard(self.session_id)
                _CV.notify_all()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


_CV = threading.Condition(threading.RLock())
_ACTIVE: dict[str, int] = {}
_BLOCKED: set[str] = set()
_WINDOWS_LOCK_STATE: dict[int, object] = {}
_WINDOWS_LOCK_ERRORS: dict[int, BaseException] = {}
_WINDOWS_API = None
# Unknown consuming operations are never retried or released by garbage
# collection. Admission is conservatively process-wide blocked thereafter.
_RETIREMENTS: dict[int, tuple[object, object, BaseException]] = {}
_RETIREMENT_GUARD = threading.RLock()
_WINDOWS_LOCK_STATE_GUARD = _RETIREMENT_GUARD


def _retain_retirement(handle, owner, error: BaseException) -> BaseException:
    with _RETIREMENT_GUARD:
        previous = _RETIREMENTS.get(id(handle))
        if previous is None:
            _RETIREMENTS[id(handle)] = (handle, owner, error)
            return error
        return previous[2]


def _retire_lock(handle, *, owner=None, primary=None, unlock=True) -> None:
    with _RETIREMENT_GUARD:
        previous = _RETIREMENTS.get(id(handle))
        if previous is not None:
            raise previous[2]
        # Publish ownership before either consuming call, including BaseException.
        pending = primary or SessionWorkBusy("session lock retirement is incomplete")
        _RETIREMENTS[id(handle)] = (handle, owner, pending)
        try:
            if unlock:
                _unlock(handle)
            handle.close()
        except BaseException as error:
            fault = primary if primary is not None else error
            _RETIREMENTS[id(handle)] = (handle, owner, fault)
            raise fault
        del _RETIREMENTS[id(handle)]


def _require_retirement_known() -> None:
    with _RETIREMENT_GUARD:
        if _RETIREMENTS:
            raise SessionWorkBusy("session lock retirement is uncertain")


TOMBSTONE_MAX_ROWS = 1_000_000
TOMBSTONE_MAX_BYTES = 256 * 1024 * 1024
TOMBSTONE_MAX_PER_BUCKET = (
    TOMBSTONE_MAX_ROWS + (16 ** 3) - 1
) // (16 ** 3)


def _store_path() -> str:
    override = os.environ.get("MALBIT_PURGE_TOMBSTONE_DB")
    if override:
        return os.path.abspath(override)
    return os.path.join(str(application_data_root()), "purge-tombstones.sqlite3")


def _identity(session_id: str) -> str:
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("session lifecycle identity is invalid")
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()


def _operation_lock_identity(session_id: str, operation: str) -> str:
    identity = _identity(f"operation\0{session_id}\0{operation}")
    # Never take EX on the bucket of this session's retained producer SH.
    # Keep producer/purge and every noncolliding operation mapping unchanged.
    if identity[:3] == _identity(session_id)[:3]:
        bucket = (int(identity[:3], 16) + 1) % 4096
        identity = f"{bucket:03x}" + identity[3:]
    return identity


def _checked_private_directory(path: str, *, create: bool) -> bool:
    """Validate one lifecycle authority directory, repairing mode only.

    Ownership and type are proven before chmod, so a hostile symlink or a
    directory owned by another account is never modified or trusted.
    """
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        if not create:
            return False
        try:
            os.mkdir(path, mode=0o700)
        except FileExistsError:
            pass
        metadata = os.lstat(path)
    if not stat.S_ISDIR(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
        raise SessionWorkBusy("session lifecycle directory is not trustworthy")
    if hasattr(os, "geteuid") and metadata.st_uid != os.geteuid():
        raise SessionWorkBusy("session lifecycle directory owner is not trustworthy")
    if metadata.st_mode & 0o077:
        os.chmod(path, 0o700)
        metadata = os.lstat(path)
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or stat.S_ISLNK(metadata.st_mode)
            or (hasattr(os, "geteuid") and metadata.st_uid != os.geteuid())
            or metadata.st_mode & 0o077
        ):
            raise SessionWorkBusy(
                "session lifecycle directory permissions are not private"
            )
    return True


@dataclass
class _SharedExclusiveLock:
    handle: object
    remaining: int
    guard: threading.Lock = field(default_factory=threading.Lock)
    error: BaseException | None = field(default=None, init=False, repr=False)

    def release(self) -> None:
        with self.guard:
            if self.error is not None:
                raise self.error
            if self.remaining <= 0:
                return
            if self.remaining > 1:
                self.remaining -= 1
                return
            try:
                _retire_lock(self.handle, owner=self)
            except BaseException as error:
                self.error = error
                raise
            self.remaining = 0


def _lifecycle_root(*, create: bool) -> str | None:
    root = os.path.dirname(_store_path())
    try:
        exists = _checked_private_directory(root, create=create)
    except FileNotFoundError:
        if not create:
            return None
        raise
    return root if exists else None


def _lock_path(identity: str) -> str:
    root = _lifecycle_root(create=True)
    directory = os.path.join(root, "purge-locks")
    _checked_private_directory(directory, create=True)
    # A fixed bucket set prevents attacker-chosen session ids from leaving an
    # unbounded number of permanent lock files. Hash collisions only serialize
    # unrelated sessions briefly; they cannot weaken the per-session fence.
    return os.path.join(directory, identity[:3] + ".lock")


def _marker_path(identity: str) -> str:
    return os.path.join(
        os.path.dirname(_store_path()),
        "purge-tombstones",
        identity[:3],
        identity + ".tombstone",
    )


def _marker_exists(identity: str) -> bool:
    """Return whether the exact marker exists, or reject broken authority.

    A malformed/unreadable directory is not evidence that *this* session was
    purged.  Treating it as a positive tombstone permanently converts a
    repairable storage problem into ``SessionPurged`` and lets one-shot final
    artifact writers silently retire their work.  The authority is still
    fail-closed: callers receive ``SessionWorkBusy`` and may retry only after
    the directory has been repaired.  An object at the exact marker pathname
    remains a conservative positive because it may be the durable half of a
    marker-first commit whose SQLite transaction did not finish.
    """
    path = _marker_path(identity)
    try:
        if _lifecycle_root(create=False) is None:
            return False
    except (OSError, SessionWorkBusy) as error:
        raise SessionWorkBusy(
            "purge tombstone root authority is unavailable"
        ) from error
    for directory in (
        os.path.dirname(os.path.dirname(path)),
        os.path.dirname(path),
    ):
        try:
            metadata = os.lstat(directory)
        except FileNotFoundError:
            return False
        except OSError as error:
            raise SessionWorkBusy(
                "purge tombstone directory authority is unavailable"
            ) from error
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or stat.S_ISLNK(metadata.st_mode)
            or (hasattr(os, "geteuid") and metadata.st_uid != os.geteuid())
            or metadata.st_mode & 0o077
        ):
            raise SessionWorkBusy(
                "purge tombstone directory authority is not trustworthy"
            )
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError as error:
        # An unreadable exact authority can never safely mean "not purged",
        # but neither does it prove that the session was purged.
        raise SessionWorkBusy(
            "purge tombstone marker authority is unavailable"
        ) from error
    return True


def _publish_marker(identity: str) -> bool:
    _lifecycle_root(create=True)
    directory = os.path.dirname(_marker_path(identity))
    marker_root = os.path.dirname(directory)
    for candidate in (marker_root, directory):
        _checked_private_directory(candidate, create=True)
    path = _marker_path(identity)
    if _marker_exists(identity):
        return False
    count = 0
    try:
        with os.scandir(directory) as entries:
            for _entry in entries:
                count += 1
                if count >= TOMBSTONE_MAX_PER_BUCKET:
                    raise SessionWorkBusy(
                        "purge tombstone bucket reached bounded capacity"
                    )
    except FileNotFoundError as error:  # pragma: no cover - hostile churn
        raise SessionWorkBusy(
            "purge tombstone directory changed during commit"
        ) from error
    temporary = path + f".{os.getpid()}.{threading.get_ident()}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = None
    try:
        descriptor = os.open(temporary, flags, 0o600)
        os.write(descriptor, b"MALBIT_PURGED_V1\n")
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = None
        os.replace(temporary, path)
        directory_descriptor = os.open(
            directory,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
        )
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        with contextlib.suppress(OSError):
            os.unlink(temporary)
    return True


def _windows_api():
    global _WINDOWS_API
    if _WINDOWS_API is None:
        import ctypes

        class OVERLAPPED(ctypes.Structure):
            _fields_ = [
                ("Internal", ctypes.c_size_t),
                ("InternalHigh", ctypes.c_size_t),
                ("Offset", ctypes.c_uint32),
                ("OffsetHigh", ctypes.c_uint32),
                ("hEvent", ctypes.c_void_p),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        pointer = ctypes.POINTER(OVERLAPPED)
        kernel.LockFileEx.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, pointer,
        ]
        kernel.UnlockFileEx.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, pointer,
        ]
        kernel.LockFileEx.restype = ctypes.c_int32
        kernel.UnlockFileEx.restype = ctypes.c_int32
        _WINDOWS_API = (kernel, OVERLAPPED)
    return _WINDOWS_API


def _try_lock(handle, *, exclusive: bool) -> bool:
    if os.name == "nt":  # pragma: no cover - actual API requires Windows CI
        import ctypes
        import msvcrt

        with _WINDOWS_LOCK_STATE_GUARD:
            descriptor = handle.fileno()
            if descriptor in _WINDOWS_LOCK_ERRORS:
                raise _WINDOWS_LOCK_ERRORS[descriptor]
            if descriptor in _WINDOWS_LOCK_STATE:
                raise OSError("session lifecycle lock is already owned")
            kernel, overlapped_type = _windows_api()
            overlapped = overlapped_type()
            _WINDOWS_LOCK_STATE[descriptor] = overlapped
            try:
                ok = kernel.LockFileEx(
                    msvcrt.get_osfhandle(descriptor),
                    0x00000001 | (0x00000002 if exclusive else 0),
                    0, 1, 0, ctypes.byref(overlapped),
                )
                error = ctypes.get_last_error() if not ok else 0
                if ok:
                    return True
                if error == 33:  # ERROR_LOCK_VIOLATION, not ERROR_NOT_LOCKED
                    del _WINDOWS_LOCK_STATE[descriptor]
                    return False
                raise OSError(error, "session lifecycle lock failed")
            except BaseException as fault:
                _WINDOWS_LOCK_ERRORS[descriptor] = fault
                _retain_retirement(handle, overlapped, fault)
                raise
    import fcntl

    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    try:
        fcntl.flock(handle.fileno(), mode | fcntl.LOCK_NB)
        return True
    except OSError as error:
        if error.errno in {errno.EACCES, errno.EAGAIN}:
            return False
        raise


def _unlock(handle) -> None:
    if os.name == "nt":  # pragma: no cover - actual API requires Windows CI
        import ctypes
        import msvcrt

        with _WINDOWS_LOCK_STATE_GUARD:
            descriptor = handle.fileno()
            if descriptor in _WINDOWS_LOCK_ERRORS:
                raise _WINDOWS_LOCK_ERRORS[descriptor]
            overlapped = _WINDOWS_LOCK_STATE.get(descriptor)
            try:
                if overlapped is None:
                    raise OSError("session lifecycle lock ownership is missing")
                kernel, _ = _windows_api()
                ok = kernel.UnlockFileEx(
                    msvcrt.get_osfhandle(descriptor),
                    0, 1, 0, ctypes.byref(overlapped),
                )
                error = ctypes.get_last_error() if not ok else 0
                if not ok:
                    raise OSError(error, "session lifecycle unlock failed")
            except BaseException as fault:
                _WINDOWS_LOCK_ERRORS[descriptor] = fault
                _retain_retirement(handle, overlapped, fault)
                raise
            del _WINDOWS_LOCK_STATE[descriptor]
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _windows_authority_root():
    from pathlib import Path

    parent = os.path.dirname(_store_path())
    os.makedirs(parent, exist_ok=True)
    return Path(parent, "windows-lifecycle")


def _acquire_windows_lock(identity: str, *, exclusive: bool, deadline: float):
    from windows_lifecycle_lock import open_lifecycle_lock

    try:
        handle = open_lifecycle_lock(_windows_authority_root(), identity[:3])
    except OSError as error:
        raise SessionWorkBusy(
            "session lifecycle lock authority is unavailable"
        ) from error
    try:
        while True:
            with _RETIREMENT_GUARD:
                _require_retirement_known()
                acquired = _try_lock(handle, exclusive=exclusive)
            if acquired:
                return handle
            if time.monotonic() >= deadline:
                raise SessionWorkBusy(
                    "session artifact process did not drain before purge"
                )
            time.sleep(0.01)
    except BaseException as error:
        with _RETIREMENT_GUARD:
            retained = _RETIREMENTS.get(id(handle))
        if retained is not None:
            raise retained[2]
        _retire_lock(handle, primary=error, unlock=False)
        raise


def _acquire_process_lock(
    identity: str, *, exclusive: bool, deadline: float
):
    """Take the bucket lock; a busy refusal says which bucket and mode it was."""
    try:
        return _acquire_process_lock_inner(identity, exclusive=exclusive, deadline=deadline)
    except SessionWorkBusy as error:
        if not hasattr(error, "bucket"):
            error.bucket = f"{identity[:3]}-{'EX' if exclusive else 'SH'}"
        raise


def _acquire_process_lock_inner(
    identity: str, *, exclusive: bool, deadline: float
):
    _require_retirement_known()
    if os.name == "nt":
        return _acquire_windows_lock(
            identity, exclusive=exclusive, deadline=deadline)
    try:
        path = _lock_path(identity)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NONBLOCK", 0)
        flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags, 0o600)
        handle = os.fdopen(descriptor, "r+b", buffering=0)
    except SessionWorkBusy:
        raise
    except OSError as error:
        raise SessionWorkBusy(
            "session lifecycle lock authority is unavailable"
        ) from error
    try:
        metadata = os.fstat(handle.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise SessionWorkBusy(
                "session lifecycle lock authority is not a regular file"
            )
        if os.name != "nt" and metadata.st_uid != os.getuid():
            raise SessionWorkBusy(
                "session lifecycle lock authority has an unexpected owner"
            )
        if stat.S_IMODE(metadata.st_mode) != 0o600:
            with contextlib.suppress(OSError, AttributeError):
                os.fchmod(handle.fileno(), 0o600)
        metadata = os.fstat(handle.fileno())
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or (os.name != "nt" and metadata.st_uid != os.getuid())
            or metadata.st_mode & 0o077
        ):
            raise SessionWorkBusy(
                "session lifecycle lock authority is not private"
            )
        while True:
            with _RETIREMENT_GUARD:
                _require_retirement_known()
                acquired = _try_lock(handle, exclusive=exclusive)
            if acquired:
                break
            if time.monotonic() >= deadline:
                raise SessionWorkBusy(
                    "session artifact process did not drain before purge"
                )
            time.sleep(0.01)
        return handle
    except BaseException as error:
        # A pending/unknown Windows operation still owns its OVERLAPPED and fd.
        with _RETIREMENT_GUARD:
            retained = _RETIREMENTS.get(id(handle))
        if retained is not None:
            raise retained[2]
        _retire_lock(handle, primary=error, unlock=False)
        if isinstance(error, OSError):
            raise SessionWorkBusy(
                "session lifecycle lock authority is unavailable"
            ) from error
        raise


def _connect() -> sqlite3.Connection:
    path = _store_path()
    _lifecycle_root(create=True)
    connection = sqlite3.connect(path, timeout=2.0)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS purged_sessions ("
        "identity TEXT PRIMARY KEY, purged_at REAL NOT NULL)"
    )
    return connection


def _commit_sqlite(connection: sqlite3.Connection) -> None:
    """Tiny deterministic fault-injection seam for marker/DB ordering."""
    connection.commit()


def _proven_present(path) -> bool:
    """False only for a proven absence; ``lexists`` also hides access errors."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        # Windows also says "not found" for a child of a regular file.
        parent = os.path.dirname(os.path.abspath(path))
        while not os.path.lexists(parent) and parent != os.path.dirname(parent):
            parent = os.path.dirname(parent)
        if not os.path.isdir(parent):
            raise NotADirectoryError(parent) from None
        return False
    return True


def is_tombstoned(session_id: str) -> bool:
    identity = _identity(session_id)
    if os.name == "nt":
        from pathlib import Path

        from windows_lifecycle_lock import read_legacy_tombstone
        from windows_tombstone_store import contains

        try:
            # A marker or legacy row carried over from another host still counts.
            if _proven_present(_marker_path(identity)):
                return True
            if _proven_present(_store_path()) and read_legacy_tombstone(
                    Path(_store_path()), identity, max_bytes=TOMBSTONE_MAX_BYTES):
                return True
            return contains(_windows_authority_root(), identity)
        except (OSError, sqlite3.Error, ValueError) as error:
            raise SessionWorkBusy(
                "Windows lifecycle tombstone custody is unavailable"
            ) from error
    marker_error = None
    try:
        if _marker_exists(identity):
            return True
    except SessionWorkBusy as error:
        marker_error = error
    try:
        connection = _connect()
    except SessionWorkBusy:
        raise
    except (OSError, sqlite3.Error) as error:
        raise SessionWorkBusy(
            "purge tombstone database authority is unavailable"
        ) from error
    try:
        try:
            durable_row = connection.execute(
                "SELECT 1 FROM purged_sessions WHERE identity=?", (identity,)
            ).fetchone() is not None
        except (OSError, sqlite3.Error) as error:
            raise SessionWorkBusy(
                "purge tombstone database authority is unavailable"
            ) from error
    finally:
        connection.close()
    # A valid SQLite row independently proves a completed purge even when the
    # redundant marker hierarchy later becomes inaccessible.  Without either
    # positive authority, preserve the transient failure classification rather
    # than manufacturing a permanent SessionPurged verdict.
    if durable_row:
        return True
    if marker_error is not None:
        raise marker_error
    return False


def is_blocked_or_tombstoned(session_id: str) -> bool:
    with _CV:
        if session_id in _BLOCKED:
            return True
    return is_tombstoned(session_id)


# Windows errors that mean "wrong path", not "busy": not found, bad name or path.
_PATH_WINERRORS = frozenset({2, 3, 123, 161, 267})


def failure_reason(exc: BaseException) -> str:
    """Type and error code of a failure and its causes; never a file name or text."""
    parts = []
    while exc is not None and len(parts) < 4:
        if isinstance(exc, OSError):
            note = exc.strerror or (exc.args[0] if exc.args and isinstance(exc.args[0], str) else "")
            parts.append(
                f"{type(exc).__name__}(winerror={getattr(exc, 'winerror', None)}, "
                f"errno={exc.errno}) {note}".strip()
            )
        elif isinstance(exc, SessionWorkBusy):
            parts.append(f"SessionWorkBusy: {exc}")
        else:
            frames = traceback.extract_tb(exc.__traceback__)
            parts.append(
                type(exc).__name__
                + (f" at {frames[-1].name}:{frames[-1].lineno}" if frames else "")
            )
        exc = exc.__cause__
    return "; caused by ".join(parts)


def lease_retryable(exc: BaseException) -> bool:
    """Busy, sharing violation (32) or access denied (5) is worth a retry; a bad path is not."""
    chain, link = [], exc
    while link is not None and len(chain) < 4:
        chain.append(link)
        link = link.__cause__
    if any(
        isinstance(link, (FileNotFoundError, NotADirectoryError))
        or getattr(link, "winerror", None) in _PATH_WINERRORS
        for link in chain
    ):
        return False
    return isinstance(exc, SessionWorkBusy) or getattr(exc, "winerror", None) in (5, 32)


@contextlib.contextmanager
def artifact_producer(session_id: str):
    """Register one exact producer before it may write session artifacts."""
    with acquire_artifact_producer(session_id):
        yield


@contextlib.contextmanager
def exclusive_operation(
    session_id: str, operation: str, *, timeout: float = 2.0
):
    """Serialize one named cross-process operation without blocking purge."""
    if not isinstance(operation, str) or not operation:
        raise ValueError("session operation identity is invalid")
    identity = _operation_lock_identity(session_id, operation)
    handle = _acquire_process_lock(
        identity,
        exclusive=True,
        deadline=time.monotonic() + max(0.01, float(timeout)),
    )
    try:
        yield
    except BaseException as error:
        _retire_lock(handle, primary=error)
        raise
    else:
        _retire_lock(handle)


def acquire_artifact_producer(
    session_id: str, *, timeout: float = 2.0
) -> ProducerLease:
    """Admit a producer whose caller may retain ownership until ``close``."""
    identity = _identity(session_id)
    handle = _acquire_process_lock(
        identity,
        exclusive=False,
        deadline=time.monotonic() + max(0.01, float(timeout)),
    )
    try:
        with _CV:
            if session_id in _BLOCKED or is_tombstoned(session_id):
                raise SessionPurged("session artifact production is fenced")
            _ACTIVE[session_id] = _ACTIVE.get(session_id, 0) + 1
        return ProducerLease(session_id, handle)
    except BaseException as error:
        if handle is not None:
            _retire_lock(handle, primary=error)
        raise


def admit_purge(
    session_id: str,
    *,
    cancel=None,
    timeout: float = 2.0,
) -> PurgeLease:
    """Block new producers, cancel queued/active work, then durably tombstone.

    Timeout happens before the tombstone and before any caller mutation.  Once
    the tombstone commits it intentionally survives cancellation or a partial
    delete, making retry conservative and restart-safe.
    """
    identity = _identity(session_id)
    deadline = time.monotonic() + max(0.01, float(timeout))
    with _CV:
        _BLOCKED.add(session_id)
    lock_handle = None
    try:
        if callable(cancel):
            cancel(session_id)
        with _CV:
            while _ACTIVE.get(session_id, 0):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SessionWorkBusy(
                        "session artifact work did not drain before purge"
                    )
                _CV.wait(timeout=min(0.05, remaining))
        lock_handle = _acquire_process_lock(
            identity, exclusive=True, deadline=deadline
        )
        return PurgeLease(session_id, lock_handle, identity)
    except BaseException as error:
        if lock_handle is not None:
            _retire_lock(lock_handle, primary=error)
        with _RETIREMENT_GUARD:
            if _RETIREMENTS:
                raise error
        with _CV:
            _BLOCKED.discard(session_id)
            _CV.notify_all()
        raise


def admit_purges(
    session_ids, *, cancel=None, timeout: float = 2.0
) -> tuple[PurgeLease, ...]:
    """Admit a bounded purge set, acquiring each hash bucket only once."""
    ordered = tuple(dict.fromkeys(session_ids))
    identities = {session_id: _identity(session_id) for session_id in ordered}
    deadline = time.monotonic() + max(0.01, float(timeout))
    with _CV:
        _BLOCKED.update(ordered)
    shared_locks = []
    try:
        for session_id in ordered:
            if callable(cancel):
                cancel(session_id)
        with _CV:
            while any(_ACTIVE.get(session_id, 0) for session_id in ordered):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SessionWorkBusy(
                        "session artifact work did not drain before purge"
                    )
                _CV.wait(timeout=min(0.05, remaining))
        groups: dict[str, list[str]] = {}
        for session_id in ordered:
            groups.setdefault(identities[session_id][:3], []).append(session_id)
        by_session = {}
        for bucket in sorted(groups):
            sessions = groups[bucket]
            handle = _acquire_process_lock(
                identities[sessions[0]], exclusive=True, deadline=deadline
            )
            shared = _SharedExclusiveLock(handle, len(sessions))
            shared_locks.append(shared)
            for session_id in sessions:
                by_session[session_id] = PurgeLease(
                    session_id, shared, identities[session_id]
                )
        return tuple(by_session[session_id] for session_id in ordered)
    except BaseException as error:
        for shared in reversed(shared_locks):
            # No aliases escaped this failed admission. Retire each physical
            # owner once, never loop over uncertain final-alias retirement.
            _retire_lock(shared.handle, owner=tuple(shared_locks), primary=error)
            shared.remaining = 0
        with _RETIREMENT_GUARD:
            if _RETIREMENTS:
                raise error
        with _CV:
            for session_id in ordered:
                _BLOCKED.discard(session_id)
            _CV.notify_all()
        raise


def commit_purges(leases) -> None:
    """Publish one prepared tombstone set with one SQLite commit."""
    leases = tuple(leases)
    if not leases:
        return
    if any(not isinstance(lease, PurgeLease) for lease in leases):
        raise ValueError("purge lease batch is invalid")
    with contextlib.ExitStack() as stack:
        for lease in sorted({id(lease): lease for lease in leases}.values(), key=id):
            stack.enter_context(lease._close_guard)
            lease._require_open()
        _commit_purges_open(leases)


def _commit_purges_open(leases) -> None:
    identities = tuple(dict.fromkeys(lease._identity_value for lease in leases))
    if os.name == "nt":
        from windows_tombstone_store import publish

        try:
            for identity in identities:
                publish(_windows_authority_root(), identity,
                        min(TOMBSTONE_MAX_PER_BUCKET, TOMBSTONE_MAX_ROWS))
        except OSError as error:
            raise SessionWorkBusy(
                "Windows purge tombstone publication failed"
            ) from error
        for lease in leases:
            lease.committed = True
        return
    connection = _connect()
    created = []
    try:
        connection.execute("BEGIN IMMEDIATE")
        row_count = int(connection.execute(
            "SELECT COUNT(*) FROM purged_sessions"
        ).fetchone()[0])
        new_count = sum(
            connection.execute(
                "SELECT 1 FROM purged_sessions WHERE identity=?", (identity,)
            ).fetchone() is None
            for identity in identities
        )
        page_count = int(connection.execute("PRAGMA page_count").fetchone()[0])
        page_size = int(connection.execute("PRAGMA page_size").fetchone()[0])
        if new_count and (
            row_count + new_count > TOMBSTONE_MAX_ROWS
            or page_count * page_size >= TOMBSTONE_MAX_BYTES
        ):
            raise SessionWorkBusy(
                "purge tombstone store reached its bounded capacity"
            )
        by_bucket: dict[str, list[str]] = {}
        for identity in identities:
            by_bucket.setdefault(identity[:3], []).append(identity)
        marker_root = os.path.join(
            _lifecycle_root(create=True), "purge-tombstones"
        )
        _checked_private_directory(marker_root, create=True)
        for bucket, bucket_identities in by_bucket.items():
            directory = os.path.join(marker_root, bucket)
            _checked_private_directory(directory, create=True)
            with os.scandir(directory) as entries:
                existing_count = 0
                for _entry in entries:
                    existing_count += 1
                    if existing_count > TOMBSTONE_MAX_PER_BUCKET:
                        raise SessionWorkBusy(
                            "purge tombstone bucket reached bounded capacity"
                        )
            additions = sum(
                not _marker_exists(identity) for identity in bucket_identities
            )
            if existing_count + additions > TOMBSTONE_MAX_PER_BUCKET:
                raise SessionWorkBusy(
                    "purge tombstone bucket reached bounded capacity"
                )
        for identity in identities:
            if _publish_marker(identity):
                created.append(_marker_path(identity))
        connection.executemany(
            "INSERT OR IGNORE INTO purged_sessions(identity,purged_at) VALUES(?,?)",
            ((identity, time.time()) for identity in identities),
        )
        if new_count:
            projected_pages = int(connection.execute(
                "PRAGMA page_count"
            ).fetchone()[0])
            if projected_pages * page_size > TOMBSTONE_MAX_BYTES:
                raise SessionWorkBusy(
                    "purge tombstone store reached its bounded capacity"
                )
        _commit_sqlite(connection)
        for lease in leases:
            lease.committed = True
    except BaseException:
        with contextlib.suppress(sqlite3.Error):
            connection.rollback()
        for path in reversed(created):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)
            directory = os.path.dirname(path)
            with contextlib.suppress(OSError):
                descriptor = os.open(
                    directory,
                    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
                )
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
        raise
    finally:
        connection.close()


def require_purge_lease(lease: PurgeLease, session_id: str) -> None:
    if not isinstance(lease, PurgeLease) or lease.session_id != session_id:
        raise ValueError("purge lease does not match session")
    lease._require_open()
    if not lease.committed or not is_tombstoned(session_id):
        raise ValueError("purge lease is not durable")


def _reset_for_tests() -> None:
    with _CV:
        _ACTIVE.clear()
        _BLOCKED.clear()
        _CV.notify_all()
