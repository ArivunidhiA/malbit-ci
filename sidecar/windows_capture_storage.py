"""Unadmitted Windows storage primitive; importing this does not enable capture.

One owner thread retains all ancestors (deny DELETE), a fresh private root,
and each canonical file. PCM denies other writers; SQLite main permits its
VFS to write but denies DELETE. No existing root is repaired or adopted.

SQLite WAL/SHM are ephemeral VFS state, not canonical files. Their creation,
deletion and recreation belongs to SQLite. This adapter deliberately does not
admit them: TokenOwner can differ from TokenUser despite inherited private
access. Until a separate, reviewed VFS lifecycle/ownership policy is implemented,
SQLite integration MUST remain disabled. A main-file checkpoint receipt alone
does not waive that gate. This primitive is not a durability profile or receipt.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes as w
from contextlib import contextmanager
from dataclasses import dataclass
import re
import sys
import threading


class StorageError(OSError):
    """Native custody, private creation, or barrier verification failed."""


def _leaf(name: str) -> str:
    if (type(name) is not str or not name or name in {".", ".."}
            or any(c in name for c in '<>:"/\\|?*\x00')
            or any(ord(c) < 32 for c in name) or name[-1] in ". "
            or re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|CLOCK\$|CONIN\$|CONOUT\$|COM[1-9¹²³]|LPT[1-9¹²³])(?:\..*)?", name)):
        raise ValueError("ambiguous Windows child name")
    return name


def _canonical_path(path: str) -> tuple[str, ...]:
    if type(path) is not str or not re.match(r"^[A-Za-z]:\\", path):
        raise ValueError("an absolute local drive path is required")
    parts = path[3:].split("\\")
    if not parts or any(not part for part in parts):
        raise ValueError("a non-root path without empty components is required")
    return (path[:3].upper(), *(_leaf(part) for part in parts))


@dataclass(frozen=True, slots=True)
class FileState:
    volume: int
    file_id: bytes
    directory: bool
    links: int
    size: int
    creation: int
    last_write: int
    change: int
    attributes: int

    @property
    def identity(self):
        return self.volume, self.file_id


class _FileId(ctypes.Structure):
    _fields_ = [("volume", ctypes.c_uint64), ("identifier", ctypes.c_ubyte * 16)]


class _Tag(ctypes.Structure):
    _fields_ = [("attributes", w.DWORD), ("tag", w.DWORD)]


class _Standard(ctypes.Structure):
    _fields_ = [("allocation", ctypes.c_int64), ("size", ctypes.c_int64),
                ("links", w.DWORD), ("delete_pending", ctypes.c_ubyte),
                ("directory", ctypes.c_ubyte)]


class _Basic(ctypes.Structure):
    _fields_ = [("creation", ctypes.c_int64), ("access", ctypes.c_int64),
                ("write", ctypes.c_int64), ("change", ctypes.c_int64),
                ("attributes", w.DWORD)]


class _IoStatus(ctypes.Structure):
    _fields_ = [("status", ctypes.c_void_p), ("information", ctypes.c_size_t)]


class _SecurityAttributes(ctypes.Structure):
    _fields_ = [("length", w.DWORD), ("descriptor", ctypes.c_void_p), ("inherit", w.BOOL)]


class _Acl(ctypes.Structure):
    _fields_ = [("revision", ctypes.c_ubyte), ("reserved", ctypes.c_ubyte),
                ("size", w.WORD), ("count", w.WORD), ("reserved2", w.WORD)]


class _UnicodeString(ctypes.Structure):
    _fields_ = [("length", w.WORD), ("maximum", w.WORD), ("buffer", w.LPWSTR)]


class _ObjectAttributes(ctypes.Structure):
    _fields_ = [("length", w.ULONG), ("root", w.HANDLE),
                ("name", ctypes.POINTER(_UnicodeString)), ("attributes", w.ULONG),
                ("security", ctypes.c_void_p), ("quality", ctypes.c_void_p)]


class _Native:
    def __init__(self):
        if sys.platform != "win32":
            raise OSError("Windows native storage is unavailable")
        self.k = ctypes.WinDLL("kernel32", use_last_error=True, winmode=0x800)
        self.a = ctypes.WinDLL("advapi32", use_last_error=True, winmode=0x800)
        self.n = ctypes.WinDLL("ntdll", use_last_error=True, winmode=0x800)
        signatures = {
            "CreateFileW": ([w.LPCWSTR, w.DWORD, w.DWORD, ctypes.POINTER(_SecurityAttributes), w.DWORD, w.DWORD, w.HANDLE], w.HANDLE),
            "CloseHandle": ([w.HANDLE], w.BOOL),
            "GetCurrentProcess": ([], w.HANDLE),
            "GetDriveTypeW": ([w.LPCWSTR], w.UINT),
            "LocalFree": ([ctypes.c_void_p], ctypes.c_void_p),
            "FlushFileBuffers": ([w.HANDLE], w.BOOL),
            "GetFileInformationByHandleEx": ([w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD], w.BOOL),
            "ReadFile": ([w.HANDLE, ctypes.c_void_p, w.DWORD, ctypes.POINTER(w.DWORD), ctypes.c_void_p], w.BOOL),
            "WriteFile": ([w.HANDLE, ctypes.c_void_p, w.DWORD, ctypes.POINTER(w.DWORD), ctypes.c_void_p], w.BOOL),
            "SetFilePointerEx": ([w.HANDLE, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), w.DWORD], w.BOOL),
            "SetEndOfFile": ([w.HANDLE], w.BOOL),
            "GetVolumeInformationByHandleW": ([w.HANDLE, w.LPWSTR, w.DWORD, ctypes.POINTER(w.DWORD), ctypes.POINTER(w.DWORD), ctypes.POINTER(w.DWORD), w.LPWSTR, w.DWORD], w.BOOL),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.k, name)
            function.argtypes, function.restype = arguments, result
        security = {
            "OpenProcessToken": ([w.HANDLE, w.DWORD, ctypes.POINTER(w.HANDLE)], w.BOOL),
            "GetTokenInformation": ([w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.POINTER(w.DWORD)], w.BOOL),
            "ConvertSidToStringSidW": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)], w.BOOL),
            "ConvertStringSecurityDescriptorToSecurityDescriptorW": ([w.LPCWSTR, w.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(w.DWORD)], w.BOOL),
            "GetSecurityInfo": ([w.HANDLE, ctypes.c_int, w.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)], w.DWORD),
            "EqualSid": ([ctypes.c_void_p, ctypes.c_void_p], w.BOOL),
            "GetSecurityDescriptorControl": ([ctypes.c_void_p, ctypes.POINTER(w.WORD), ctypes.POINTER(w.DWORD)], w.BOOL),
            "GetAce": ([ctypes.c_void_p, w.DWORD, ctypes.POINTER(ctypes.c_void_p)], w.BOOL),
        }
        for name, (arguments, result) in security.items():
            function = getattr(self.a, name)
            function.argtypes, function.restype = arguments, result
        self.flush_namespace = self.n.NtFlushBuffersFileEx
        self.flush_namespace.argtypes = [w.HANDLE, w.ULONG, ctypes.c_void_p, w.ULONG, ctypes.POINTER(_IoStatus)]
        self.flush_namespace.restype = ctypes.c_int32
        self.create_native = self.n.NtCreateFile
        self.create_native.argtypes = [ctypes.POINTER(w.HANDLE), w.DWORD,
            ctypes.POINTER(_ObjectAttributes), ctypes.POINTER(_IoStatus),
            ctypes.c_void_p, w.DWORD, w.DWORD, w.DWORD, w.DWORD, ctypes.c_void_p, w.ULONG]
        self.create_native.restype = ctypes.c_int32

    def checked(self, function, *args):
        ctypes.set_last_error(0)
        result = function(*args)
        if not result:
            raise ctypes.WinError(ctypes.get_last_error())
        return result

    def close(self, handle):
        self.checked(self.k.CloseHandle, handle)

    def free(self, pointer):
        if pointer.value and self.k.LocalFree(pointer) is not None:
            raise StorageError("native security allocation release failed")

    @contextmanager
    def token_user(self):
        token = w.HANDLE()
        self.checked(self.a.OpenProcessToken, self.k.GetCurrentProcess(), 8, ctypes.byref(token))
        try:
            buffer, length = ctypes.create_string_buffer(4096), w.DWORD()
            self.checked(self.a.GetTokenInformation, token, 1, buffer, len(buffer), ctypes.byref(length))
            if not ctypes.sizeof(ctypes.c_void_p) <= length.value <= len(buffer):
                raise StorageError("invalid TokenUser buffer")
            yield ctypes.cast(buffer, ctypes.POINTER(ctypes.c_void_p))[0]
        finally:
            self.close(token)

    @contextmanager
    def creation_security(self):
        with self.token_user() as sid:
            text, descriptor = ctypes.c_void_p(), ctypes.c_void_p()
            try:
                self.checked(self.a.ConvertSidToStringSidW, sid, ctypes.byref(text))
                user = ctypes.wstring_at(text)
                self.checked(self.a.ConvertStringSecurityDescriptorToSecurityDescriptorW,
                             f"O:{user}D:P(A;OICI;FA;;;{user})", 1, ctypes.byref(descriptor), None)
                yield _SecurityAttributes(ctypes.sizeof(_SecurityAttributes), descriptor, False)
            finally:
                try:
                    self.free(descriptor)
                finally:
                    self.free(text)

    def open_ancestor(self, path, *, namespace_parent=False):
        access = 0x80 | 0x20000 | 0x100000 | (2 if namespace_parent else 0)
        handle = self.k.CreateFileW(path, access, 1, None, 3, 0x02200000, None)
        if handle == w.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        return handle

    def open_child(self, parent, name, *, directory=False, create=False,
                   sqlite_writer=False, namespace_parent=False):
        """Relative OPEN/CREATE under held parent, independent of drive aliases."""
        _leaf(name)
        encoded = name.encode("utf-16-le")
        if len(encoded) > 65532:
            raise ValueError("child component is too long")
        buffer = ctypes.create_unicode_buffer(name)
        string = _UnicodeString(len(encoded), len(encoded) + 2, ctypes.cast(buffer, w.LPWSTR))
        handle, io = w.HANDLE(), _IoStatus()
        def acquire(security):
            access = (0x80 | 0x20000 | 0x100000) if directory else (0x80000000 | 0x20000 | 0x100000)
            if directory and (create or namespace_parent):
                access |= 2
            if create and not directory:
                access |= 0x40000000
            # A read-only file observer must share the canonical handle's
            # existing WRITE access. The original handle still denies every
            # other writer; bilateral sharing never grants observer write access.
            share = 3 if sqlite_writer or (not create and not directory) else 1
            attributes = _ObjectAttributes(ctypes.sizeof(_ObjectAttributes), parent,
                ctypes.pointer(string), 0x40, security.descriptor if security else None, None)
            status = int(self.create_native(ctypes.byref(handle), access,
                ctypes.byref(attributes), ctypes.byref(io), None, 0x10 if directory else 0x80,
                share, 2 if create else 1, (1 if directory else 0x40) | 0x20 | 0x00200000, None, 0))
            completed = ctypes.c_int32(int(io.status or 0)).value
            if status != 0 or completed != 0 or io.information != (2 if create else 1) or not handle.value:
                raise StorageError("atomic relative OPEN/CREATE failed")
        try:
            if create:
                with self.creation_security() as security:
                    acquire(security)
            else:
                acquire(None)
            return handle.value
        except BaseException:
            if handle.value:
                self.close(handle.value)
            raise

    def state(self, handle, directory):
        identity, tag, info, basic = _FileId(), _Tag(), _Standard(), _Basic()
        for kind, value in ((18, identity), (9, tag), (1, info), (0, basic)):
            self.checked(self.k.GetFileInformationByHandleEx, handle, kind, ctypes.byref(value), ctypes.sizeof(value))
        if (tag.tag or tag.attributes & 0x400 or info.delete_pending
                or bool(info.directory) != directory
                or (info.links < 1 if directory else info.links != 1)):
            raise StorageError("reparse, link, kind, or deletion state refused")
        return FileState(identity.volume, bytes(identity.identifier), directory, info.links,
                         info.size, basic.creation, basic.write, basic.change, tag.attributes)

    def private(self, handle):
        owner, dacl, descriptor = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        status = self.a.GetSecurityInfo(handle, 1, 5, ctypes.byref(owner), None,
                                       ctypes.byref(dacl), None, ctypes.byref(descriptor))
        try:
            if status:
                raise ctypes.WinError(status)
            with self.token_user() as user:
                control, revision, ace = w.WORD(), w.DWORD(), ctypes.c_void_p()
                self.checked(self.a.GetSecurityDescriptorControl, descriptor, ctypes.byref(control), ctypes.byref(revision))
                if not dacl.value or not control.value & 0x1000 or not self.a.EqualSid(owner, user):
                    raise StorageError("private TokenUser owner/protected DACL refused")
                acl = ctypes.cast(dacl, ctypes.POINTER(_Acl)).contents
                if acl.count != 1:
                    raise StorageError("private DACL must have one ACE")
                self.checked(self.a.GetAce, dacl, 0, ctypes.byref(ace))
                header = ctypes.string_at(ace, 8)
                if (header[0] != 0 or header[1] != 3
                        or int.from_bytes(header[4:8], "little") != 0x1F01FF
                        or not self.a.EqualSid(ace.value + 8, user)):
                    raise StorageError("private ACE differs from explicit TokenUser creation")
        finally:
            self.free(descriptor)

    def namespace_barrier(self, handle):
        io = _IoStatus()
        status = int(self.flush_namespace(handle, 0, None, 0, ctypes.byref(io)))
        completed = ctypes.c_int32(int(io.status or 0)).value
        if status != 0 or completed != 0:
            raise StorageError(f"namespace flush failed: NTSTATUS={status}, IO_STATUS={completed}")


class HeldFile:
    """Thread-confined native file; position is never shared through a CRT fd."""
    def __init__(self, root, name, handle, sqlite_writer):
        self.root, self.name, self.handle = root, name, handle
        self.sqlite_writer = sqlite_writer
        self.initial = root.native.state(handle, False)
        root.native.private(handle)

    def state(self):
        self.root.validate()
        if self.handle is None:
            raise StorageError("file custody is closed")
        observed = self.root.native.state(self.handle, False)
        self.root.native.private(self.handle)
        if observed.identity != self.initial.identity:
            raise StorageError("file identity changed")
        # A second pathname handle proves the current binding, not just a held
        # orphan. READ access and denyDELETE are compatible with SQLite's VFS.
        other = self.root.native.open_child(self.root.handle, self.name,
                                            sqlite_writer=self.sqlite_writer)
        try:
            if self.root.native.state(other, False).identity != observed.identity:
                raise StorageError("pathname binding changed")
        finally:
            self.root.native.close(other)
        return observed

    def _seek(self, offset):
        if type(offset) is not int or not 0 <= offset <= (1 << 63) - 1:
            raise ValueError("invalid file offset")
        self.root.native.checked(self.root.native.k.SetFilePointerEx, self.handle, offset, None, 0)

    def readback(self, offset, length):
        if type(length) is not int or not 0 <= length <= 4 * 1024 * 1024:
            raise ValueError("readback length exceeds frame bound")
        before = self.state()
        self._seek(offset)
        data, count = ctypes.create_string_buffer(length), w.DWORD()
        self.root.native.checked(self.root.native.k.ReadFile, self.handle, data, length, ctypes.byref(count), None)
        after = self.state()
        if before != after or count.value != length:
            raise StorageError("file generation changed or readback was short")
        return data.raw[:length]

    def append(self, expected: FileState, data: bytes):
        if self.sqlite_writer:
            raise StorageError("SQLite writes belong to its VFS")
        if type(data) is not bytes or not 0 < len(data) <= 4 * 1024 * 1024:
            raise ValueError("invalid canonical PCM frame")
        if self.state() != expected:
            raise StorageError("stale canonical generation")
        self._seek(expected.size)
        count = w.DWORD()
        self.root.native.checked(self.root.native.k.WriteFile, self.handle, data, len(data), ctypes.byref(count), None)
        if count.value != len(data):
            raise StorageError("partial canonical write; recovery required")
        return self.state()

    def truncate(self, expected: FileState, size: int):
        if self.sqlite_writer or type(size) is not int or not 0 <= size <= expected.size:
            raise ValueError("invalid canonical rollback boundary")
        if self.state() != expected:
            raise StorageError("stale canonical rollback generation")
        self._seek(size)
        self.root.native.checked(self.root.native.k.SetEndOfFile, self.handle)
        return self.state()

    def flush(self):
        before = self.state()
        self.root.native.checked(self.root.native.k.FlushFileBuffers, self.handle)
        after = self.state()
        if before != after:
            raise StorageError("file generation changed during barrier")
        return after

    def close(self):
        self.root._thread()
        if self.handle is not None:
            self.root.native.close(self.handle)
            self.handle = None


class SessionRoot:
    """Fresh-root custody only; no recovery adoption or path repair."""
    def __init__(self, native, path):
        self.native, self.path = native, path
        self.thread = threading.get_ident()
        self.ancestors, self.files = [], []
        self.handle = None

    @classmethod
    def admit(cls, path: str):
        parts = _canonical_path(path)
        native = _Native()
        root = cls(native, parts[0] + "\\".join(parts[1:]))
        try:
            if native.k.GetDriveTypeW(parts[0]) != 3:
                raise StorageError("only fixed local NTFS storage is eligible")
            components = (None, *parts[1:-1])
            for index, component in enumerate(components):
                if component is None:
                    handle = native.open_ancestor(parts[0], namespace_parent=len(components) == 1)
                else:
                    handle = native.open_child(root.ancestors[-1][0], component, directory=True,
                                               namespace_parent=index == len(components) - 1)
                try:
                    initial = native.state(handle, True)
                    if root.ancestors and initial.volume != root.ancestors[0][1].volume:
                        raise StorageError("ancestor crossed the admitted volume")
                except BaseException:
                    native.close(handle)
                    raise
                root.ancestors.append((handle, initial))
            filesystem = ctypes.create_unicode_buffer(32)
            native.checked(native.k.GetVolumeInformationByHandleW, root.ancestors[0][0], None, 0,
                           None, None, None, filesystem, len(filesystem))
            if filesystem.value != "NTFS":
                raise StorageError("non-NTFS storage refused")
            # FILE_CREATE refuses an existing name and returns custody atomically.
            root.handle = native.open_child(root.ancestors[-1][0], parts[-1], directory=True, create=True)
            root.initial = native.state(root.handle, True)
            native.private(root.handle)
            root.validate()
            native.namespace_barrier(root.handle)
            native.namespace_barrier(root.ancestors[-1][0])
            return root
        except BaseException as primary:
            try:
                root.close()
            except BaseException as cleanup:
                primary.add_note(f"custody close also failed: {cleanup!r}")
            raise

    def _thread(self):
        if threading.get_ident() != self.thread:
            raise StorageError("storage custody belongs to one owner thread")

    def validate(self):
        self._thread()
        if self.handle is None:
            raise StorageError("root custody is closed")
        for handle, initial in self.ancestors:
            if self.native.state(handle, True).identity != initial.identity:
                raise StorageError("ancestor custody changed")
        if self.native.state(self.handle, True).identity != self.initial.identity:
            raise StorageError("root custody changed")
        self.native.private(self.handle)

    def create_file(self, name: str, *, sqlite_writer=False):
        name = _leaf(name)
        self.validate()
        if type(sqlite_writer) is not bool:
            raise ValueError("sqlite_writer must be boolean")
        if sqlite_writer and name != "capture_hwm.sqlite3":
            raise ValueError("only the explicit main database may share writes")
        if name.endswith(("-wal", "-shm", "-journal")):
            raise StorageError("ephemeral SQLite sidecars require separate lifecycle admission")
        handle = self.native.open_child(self.handle, name, create=True, sqlite_writer=sqlite_writer)
        try:
            file = HeldFile(self, name, handle, sqlite_writer)
        except BaseException:
            self.native.close(handle)
            raise
        self.files.append(file)
        file.flush()
        self.namespace_barrier()
        return file

    def namespace_barrier(self):
        self.validate()
        self.native.namespace_barrier(self.handle)
        self.validate()

    def close(self):
        self._thread()
        errors = []
        for file in reversed(self.files):
            try:
                file.close()
            except BaseException as error:
                errors.append(error)
        if self.handle is not None:
            try:
                self.native.close(self.handle)
                self.handle = None
            except BaseException as error:
                errors.append(error)
        remaining = []
        for handle, initial in reversed(self.ancestors):
            try:
                self.native.close(handle)
            except BaseException as error:
                remaining.append((handle, initial))
                errors.append(error)
        self.ancestors = list(reversed(remaining))
        if errors:
            raise BaseExceptionGroup("native storage close failed", errors)
