"""The ``os`` calls of the PCM capture path, for Windows.

The three capture modules do ``if os.name == "nt": import windows_capture_os as
os``; every name not defined here is the real ``os``. POSIX never imports this.

* A directory descriptor holds every path component with no delete sharing, so
  nothing on the path can be renamed, removed or swapped while it is open. That
  is what makes ``dir_fd``-relative names safe. The one exception is this
  process's own ``rename``/``rmdir`` of a held folder, which POSIX allows: see
  ``_released``.
* ``O_NOFOLLOW`` refuses any reparse point, ``O_EXCL`` is CREATE_NEW, and
  identity is the NTFS file id reported by ``os.fstat``/``os.stat``.
* Files are always binary. Files created here get an owner-only DACL.
* ``st_mode`` reads 0o600 only when the DACL really grants nobody but the
  current user, SYSTEM and Administrators; otherwise the capture checks fail.

No power-loss claim is made.
"""
from __future__ import annotations

import contextlib
import ctypes
import errno
import msvcrt
import os as _os
from pathlib import Path
import stat as _stat
import threading

from windows_capture_storage import _Native, _leaf, w

O_CLOEXEC = _os.O_NOINHERIT
O_NONBLOCK = 0  # regular files only; nothing on this path can block on open
O_NOFOLLOW = 1 << 24
O_DIRECTORY = 1 << 25

_DIRECTORY_BASE = 1 << 30  # far above any CRT descriptor
_REPARSE = 0x400
_GENERIC_READ, _GENERIC_WRITE = 0x80000000, 0x40000000

_native = _Native()
_directories: dict[int, tuple[Path, list]] = {}
_next_directory = _DIRECTORY_BASE
_lock = threading.Lock()
_position = threading.Lock()


def __getattr__(name):
    return getattr(_os, name)


def _create(path, access, disposition, flags, security=None):
    handle = _native.k.CreateFileW(str(path), access, 3, security, disposition, flags, None)
    if handle == w.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    return handle


def _hold(path):
    """Pin one folder (no delete sharing) and return (handle, identity)."""
    # FILE_LIST_DIRECTORY: share modes are ignored for attribute-only handles.
    handle = _create(path, 0x1 | 0x80 | 0x20000 | 0x100000, 3, 0x02200000)
    try:
        return handle, _native.state(handle, True).identity  # refuses reparse points and files
    except BaseException:
        _native.close(handle)
        raise


@contextlib.contextmanager
def _released(path):
    """Windows refuses to rename or remove a folder this process holds open.

    Let go of that folder's own handle for the one call, then pin it again where
    the caller says it went (``moved``; ``None`` for removed), refusing a
    different folder. Its parents stay pinned throughout.
    """
    with _lock:
        held = [d for d, (name, _) in _directories.items() if name == path]
    identities, moved = [], []
    for descriptor in held:
        handle = _directories[descriptor][1].pop()
        identities.append(_native.state(handle, True).identity)
        _native.close(handle)
    try:
        yield moved
    finally:
        now = moved[0] if moved else path
        if now is not None:
            for descriptor, identity in zip(held, identities):
                handle, found = _hold(now)
                if found != identity:
                    _native.close(handle)
                    raise OSError(errno.EBUSY, "held folder was swapped", str(now))
                chain = _directories[descriptor][1]
                chain.append(handle)
                _directories[descriptor] = (now, chain)


def _open_directory(path) -> int:
    global _next_directory
    path = Path(_os.path.abspath(path))
    if len(path.anchor) != 3:
        raise OSError(errno.EINVAL, "a local drive directory is required", str(path))
    held, current = [], Path(path.anchor)
    try:
        for part in (None, *path.parts[1:]):
            if part is not None:
                current /= _leaf(part)
            held.append(_hold(current)[0])
    except BaseException:
        for handle in reversed(held):
            _native.close(handle)
        raise
    with _lock:
        descriptor, _next_directory = _next_directory, _next_directory + 1
        _directories[descriptor] = (path, held)
    return descriptor


def directory_path(descriptor: int) -> Path:
    """The held name of an open directory descriptor."""
    try:
        return _directories[descriptor][0]
    except KeyError:
        raise OSError(errno.EBADF, "not an open directory descriptor") from None


def _resolve(path, dir_fd):
    return path if dir_fd is None else directory_path(dir_fd) / _leaf(_os.fspath(path))


def open(path, flags, mode=0o777, *, dir_fd=None):  # noqa: A001 - os.open
    path = _resolve(path, dir_fd)
    if flags & O_DIRECTORY:
        return _open_directory(path)
    if flags & _os.O_TRUNC:
        raise ValueError("O_TRUNC is not used on the capture path")
    access = {0: _GENERIC_READ, 1: _GENERIC_WRITE}.get(
        flags & 3, _GENERIC_READ | _GENERIC_WRITE)
    native_flags = 0x80 | (0x00200000 if flags & O_NOFOLLOW else 0)
    if flags & _os.O_CREAT:
        disposition = 1 if flags & _os.O_EXCL else 4
        with _native.creation_security() as security:
            handle = _create(path, access, disposition, native_flags, security)
    else:
        handle = _create(path, access, 3, native_flags)
    try:
        if flags & O_NOFOLLOW:
            information = (w.DWORD * 2)()
            _native.checked(_native.k.GetFileInformationByHandleEx, handle, 9,
                            ctypes.byref(information), ctypes.sizeof(information))
            if information[0] & _REPARSE:
                raise OSError(errno.ELOOP, "reparse point refused", str(path))
        descriptor = msvcrt.open_osfhandle(handle, flags & _os.O_APPEND)
    except BaseException:
        _native.close(handle)
        raise
    msvcrt.setmode(descriptor, _os.O_BINARY)
    return descriptor


def close(descriptor):
    if descriptor < _DIRECTORY_BASE:
        return _os.close(descriptor)
    with _lock:
        entry = _directories.pop(descriptor, None)
    if entry is None:
        raise OSError(errno.EBADF, "not an open directory descriptor")
    for handle in reversed(entry[1]):
        _native.close(handle)


def _private(handle) -> bool:
    """True when the owner and every allow ACE are this user, SYSTEM or Administrators."""
    owner, dacl, descriptor = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    if _native.a.GetSecurityInfo(handle, 1, 5, ctypes.byref(owner), None,
                                 ctypes.byref(dacl), None, ctypes.byref(descriptor)):
        return False
    try:
        if not owner.value or not dacl.value:
            return False
        with _native.token_user() as user:
            def trusted(sid, *, owner_only=False):
                if _native.a.EqualSid(sid, user):
                    return True
                text = ctypes.c_void_p()
                _native.checked(_native.a.ConvertSidToStringSidW, sid, ctypes.byref(text))
                try:
                    # S-1-3-4 is OWNER RIGHTS; the owner is already checked.
                    allowed = {"S-1-5-32-544"} if owner_only else {
                        "S-1-5-18", "S-1-5-32-544", "S-1-3-4"}
                    return ctypes.wstring_at(text) in allowed
                finally:
                    _native.free(text)

            if not trusted(owner.value, owner_only=True):
                return False
            count = ctypes.cast(dacl, ctypes.POINTER(w.WORD))[2]
            for index in range(count):
                ace = ctypes.c_void_p()
                _native.checked(_native.a.GetAce, dacl, index, ctypes.byref(ace))
                kind, flags = ctypes.string_at(ace, 2)
                if kind == 1 or flags & 0x08:  # deny, or inherit-only
                    continue
                if kind != 0 or not trusted(ace.value + 8):
                    return False
        return True
    finally:
        _native.free(descriptor)


def _posix(result, private: bool):
    """Same identity and times; POSIX owner and mode as the capture checks read them."""
    values = {name: getattr(result, name) for name in dir(result) if name.startswith("st_")}
    if private:
        mode = 0o700 if _stat.S_ISDIR(result.st_mode) else 0o600
        values["st_mode"] = _stat.S_IFMT(result.st_mode) | mode
    values["st_uid"] = 0
    # A path's st_ctime is the creation time but a handle's is the change time,
    # so callers that compare the two views get the one value both agree on.
    values["st_ctime_ns"] = values["st_birthtime_ns"]
    values["st_ctime"] = values["st_birthtime"]
    return _Stat(values)


class _Stat:
    def __init__(self, values):
        self.__dict__.update(values)


def geteuid() -> int:
    return 0


def fstat(descriptor):
    if descriptor >= _DIRECTORY_BASE:
        path, held = _directories[descriptor]
        return _posix(_os.stat(path, follow_symlinks=False), _private(held[-1]))
    return _posix(_os.fstat(descriptor), _private(msvcrt.get_osfhandle(descriptor)))


def stat(path, *, dir_fd=None, follow_symlinks=True):
    path = _resolve(path, dir_fd)
    result = _os.stat(path, follow_symlinks=follow_symlinks)
    handle = _create(path, 0x20000, 3, 0x02200000 if not follow_symlinks else 0x02000000)
    try:
        return _posix(result, _private(handle))
    finally:
        _native.close(handle)


def lstat(path, *, dir_fd=None):
    return stat(path, dir_fd=dir_fd, follow_symlinks=False)


def mkdir(path, mode=0o777, *, dir_fd=None):
    path = _resolve(path, dir_fd)
    _os.mkdir(path, mode)
    if not mode & 0o077:
        from windows_session_output import protect_directory

        protect_directory(path)


def replace(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
    from windows_session_output import replace_file

    source = Path(_os.path.abspath(_resolve(src, src_dir_fd)))
    target = Path(_os.path.abspath(_resolve(dst, dst_dir_fd)))
    with _released(source) as moved:
        replace_file(source, target)
        moved.append(target)


rename = replace  # POSIX rename overwrites a file


def link(src, dst, *, src_dir_fd=None, dst_dir_fd=None, follow_symlinks=True):
    _os.link(_resolve(src, src_dir_fd), _resolve(dst, dst_dir_fd))


def rmdir(path, *, dir_fd=None):
    path = Path(_os.path.abspath(_resolve(path, dir_fd)))
    with _released(path) as moved:
        _os.rmdir(path)
        moved.append(None)


def _listable(path):
    is_directory = isinstance(path, int) and path >= _DIRECTORY_BASE
    return directory_path(path) if is_directory else path


def listdir(path="."):
    return _os.listdir(_listable(path))


def scandir(path="."):
    return _os.scandir(_listable(path))


def dup(descriptor):
    if descriptor < _DIRECTORY_BASE:
        return _os.dup(descriptor)
    return _open_directory(directory_path(descriptor))


def fchmod(descriptor, mode):
    """Nothing to do: access is the DACL set at creation, which fstat checks."""


def unlink(path, *, dir_fd=None):
    _os.unlink(_resolve(path, dir_fd))


def _flush_read_only(descriptor):
    """POSIX flushes through a read-only descriptor; Windows needs write access,
    so flush the same file through a second handle. A real bad descriptor or a
    file this user cannot write still fails."""
    reopen = _native.k.ReOpenFile
    reopen.argtypes, reopen.restype = [w.HANDLE, w.DWORD, w.DWORD, w.DWORD], w.HANDLE
    handle = reopen(msvcrt.get_osfhandle(descriptor), _GENERIC_WRITE, 3, 0)
    if handle == w.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        _native.checked(_native.k.FlushFileBuffers, handle)
    finally:
        _native.close(handle)


def fsync(descriptor):
    if descriptor < _DIRECTORY_BASE:
        try:
            return _os.fsync(descriptor)
        except OSError as error:
            if error.errno != errno.EBADF:
                raise
            return _flush_read_only(descriptor)
    from windows_capture_backend import WindowsNtfsBackend

    WindowsNtfsBackend().flush_directory(directory_path(descriptor))


def _at(descriptor, offset, operation, value):
    # shortcut: one lock for all positional I/O and no protection against a
    # concurrent sequential read on the same descriptor; capture uses one owner
    # thread per descriptor.
    with _position:
        before = _os.lseek(descriptor, 0, _os.SEEK_CUR)
        try:
            _os.lseek(descriptor, offset, _os.SEEK_SET)
            return operation(descriptor, value)
        finally:
            _os.lseek(descriptor, before, _os.SEEK_SET)


def pread(descriptor, length, offset):
    return _at(descriptor, offset, _os.read, length)


def pwrite(descriptor, data, offset):
    return _at(descriptor, offset, _os.write, data)
