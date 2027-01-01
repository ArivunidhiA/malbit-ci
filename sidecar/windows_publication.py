"""Held-handle publication into a verified local NTFS directory.

Windows counterpart of ``atomic_publication.PublicationDirectory``. Every
directory on the canonical path is held without delete sharing, so it cannot be
renamed or removed (and so not swapped for a junction) while publication runs.
Write sharing must stay allowed (renaming a file into a directory writes it),
so an empty target could still be made a reparse point in place; the fence runs
again once the staged file exists, before any content is written. Published files inherit the directory's ACL. Writes are flushed and
normally renamed with write-through; no power-loss claim is made.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
from pathlib import Path
import secrets
import stat

from windows_capture_storage import StorageError, _Native, _leaf, w

_REPARSE = 0x400
_REPLACE_EXISTING, _WRITE_THROUGH = 0x1, 0x8


class PublicationDirectory:
    def __init__(self, path):
        self.requested = Path(path).absolute()
        # Explicit legacy local aliases select their canonical directory once.
        self.canonical = self.requested.resolve()
        self._held: list = []
        self._staged: dict = {}

    def __enter__(self):
        parts = self.canonical.parts
        if len(self.canonical.anchor) != 3:
            raise StorageError("publication requires a local drive directory")
        native = self._native = _Native()
        try:
            current = Path(parts[0])
            self._hold(current)
            for part in parts[1:]:
                current /= _leaf(part)
                with contextlib.suppress(FileExistsError):
                    os.mkdir(current)
                self._hold(current)
            if native.k.GetDriveTypeW(parts[0]) != 3:
                raise StorageError("publication requires fixed local storage")
            self.identity = self._held[-1][1]
            self.fence()
            return self
        except BaseException:
            self.__exit__()
            raise

    def _hold(self, path):
        native = self._native
        # FILE_LIST_DIRECTORY matters: share modes are not enforced for handles
        # that only read attributes.
        handle = native.k.CreateFileW(str(path), 0x1 | 0x80 | 0x20000 | 0x100000,
                                      3, None, 3, 0x02200000, None)
        if handle == w.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            identity = native.state(handle, True).identity
        except BaseException:
            native.close(handle)
            raise
        self._held.append((handle, identity))

    def __exit__(self, *_error):
        while self._held:
            self._native.close(self._held.pop()[0])

    def fence(self):
        if not self._held or self.requested.resolve() != self.canonical:
            raise StorageError("publication directory identity changed")
        for handle, identity in self._held:
            if self._native.state(handle, True).identity != identity:
                raise StorageError("publication directory identity changed")

    def _path(self, name):
        return self.canonical / _leaf(name)

    def authorize(self, session_dir, path, kind):
        import external_artifacts

        return external_artifacts.authorize(
            session_dir, path, kind,
            expected_destination=str(self._path(Path(path).name)))

    def _regular(self, name, *, missing=False):
        try:
            info = os.lstat(self._path(name))
        except FileNotFoundError:
            if missing:
                return None
            raise
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_file_attributes & _REPARSE):
            raise StorageError("publication member is not a singly linked regular file")
        return info.st_dev, info.st_ino

    def remove(self, name):
        identity = self._staged.pop(name, None)
        if identity is None:
            return
        with contextlib.suppress(FileNotFoundError):
            if self._regular(name) == identity:
                os.unlink(self._path(name))

    def promote(self, source, destination, *, exclusive=False):
        self.fence()
        identity = self._regular(source)
        if self._staged.get(source) != identity:
            raise StorageError("publication source identity changed")
        previous = self._regular(destination, missing=True)
        flags = _WRITE_THROUGH | (0 if exclusive else _REPLACE_EXISTING)
        move = self._native.k.MoveFileExW
        move.argtypes, move.restype = [w.LPCWSTR, w.LPCWSTR, w.DWORD], w.BOOL
        # Without REPLACE_EXISTING an existing name raises FileExistsError.
        try:
            self._native.checked(move, str(self._path(source)),
                                 str(self._path(destination)), flags)
        except PermissionError as exc:
            if (exc.winerror != 5 or exclusive or previous is None
                    or self._path(destination).suffix.lower() != ".docx"):
                raise
            self._replace_readable_doc(source, destination, previous)
        self._staged.pop(source)
        self._staged[destination] = identity
        self.fence()

    def _replace_readable_doc(self, source, destination, previous):
        """Keep delete-sharing readers on the old draft. Respect all other locks."""
        native = self._native
        target = str(self._path(destination))
        length = len(target.encode("utf-16-le"))

        class RenameInfo(ctypes.Structure):
            _fields_ = [("flags", w.DWORD), ("root", w.HANDLE), ("length", w.DWORD),
                        ("name", w.WCHAR * (length // 2 + 1))]

        # Request DELETE before using POSIX replacement, which alone would
        # override readers that explicitly deny deletion. Exclude active writers.
        with contextlib.ExitStack() as stack:
            for name in (destination, source):
                handle = native.k.CreateFileW(str(self._path(name)), 0x10000 | 0x80,
                                              5, None, 3, 0x00200000, None)
                if handle == w.HANDLE(-1).value:
                    raise ctypes.WinError(ctypes.get_last_error())
                stack.callback(native.close, handle)
                native.state(handle, False)
            self.fence()
            if (self._regular(source) != self._staged[source]
                    or self._regular(destination) != previous):
                raise StorageError("document identity changed during replacement")
            rename = native.k.SetFileInformationByHandle
            rename.argtypes = [w.HANDLE, w.DWORD, ctypes.c_void_p, w.DWORD]
            rename.restype = w.BOOL
            info = RenameInfo(3, None, length, target)  # REPLACE_IF_EXISTS | POSIX_SEMANTICS
            native.checked(rename, handle, 22, ctypes.byref(info), ctypes.sizeof(info))

    def write_reserved(self, name, render):
        """Render into a caller-registered private reservation without reopening it."""
        self.fence()
        with open(self._path(name), "xb") as output:
            info = os.fstat(output.fileno())
            self._staged[name] = info.st_dev, info.st_ino
            self.fence()  # the directory is non-empty now: it cannot change kind
            render(output)
            output.flush()
            os.fsync(output.fileno())
        self.fence()

    def write(self, name, render, *, exclusive=False):
        self.fence()
        _leaf(name)
        temporary = ".malbit-" + secrets.token_hex(16) + ".tmp"
        try:
            self.write_reserved(temporary, render)
            self.promote(temporary, name, exclusive=exclusive)
        finally:
            self.remove(temporary)
