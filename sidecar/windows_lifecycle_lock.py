"""Win32 lifecycle bucket custody and read-only legacy tombstone evidence."""

from contextlib import closing
import ctypes
import os
import re
import sqlite3
from pathlib import Path

from windows_capture_storage import (
    StorageError, _Native, _ObjectAttributes, _UnicodeString, _IoStatus,
    _canonical_path, _leaf, w,
)

_STATUS_OBJECT_NAME_NOT_FOUND = ctypes.c_int32(0xC0000034).value


class _LifecycleNative(_Native):
    def open_member(
        self, parent, name, *, directory, create, namespace_parent=False,
        absent_ok=False, frozen_read=False,
    ):
        """Hold a relative member without granting rename or reparse traversal."""
        _leaf(name)
        length = len(name.encode("utf-16-le"))
        if length > 510:
            raise ValueError("lifecycle component exceeds NTFS name bound")
        buffer = ctypes.create_unicode_buffer(name)
        string = _UnicodeString(length, length + 2, ctypes.cast(buffer, w.LPWSTR))
        access = 0x20000 | 0x100000  # READ_CONTROL | SYNCHRONIZE
        if directory:
            access |= 0x80 | 0x20  # FILE_READ_ATTRIBUTES | FILE_TRAVERSE
            if create or namespace_parent:
                access |= 0x2 | 0x4  # FILE_ADD_FILE | FILE_ADD_SUBDIRECTORY
        else:
            access |= 0x80000000  # GENERIC_READ
            if not frozen_read:
                access |= 0x40000000  # GENERIC_WRITE
        handle, io = w.HANDLE(), _IoStatus()

        def acquire(security):
            attributes = _ObjectAttributes(ctypes.sizeof(_ObjectAttributes), parent,
                ctypes.pointer(string), 0x40, security.descriptor if security else None, None)
            status = int(self.create_native(
                ctypes.byref(handle), access, ctypes.byref(attributes), ctypes.byref(io),
                None, 0x10 if directory else 0x80,
                1 if frozen_read else 3, 3 if create else 1,
                (1 if directory else 0x40) | 0x20 | 0x00200000, None, 0,
            ))
            completed = ctypes.c_int32(int(io.status or 0)).value
            if absent_ok and not create and status == _STATUS_OBJECT_NAME_NOT_FOUND and not handle.value:
                return
            if (status != 0 or completed != 0
                    or io.information not in ((1, 2) if create else (1,)) or not handle.value):
                raise StorageError(f"relative lifecycle OPEN/CREATE refused: "
                                   f"NTSTATUS={status}, IO_STATUS={completed}, disposition={io.information}")

        try:
            if create:
                with self.creation_security() as security:
                    acquire(security)
            else:
                acquire(None)
        except BaseException:
            if handle.value:
                self.close(handle.value)
            raise
        return handle.value, io.information == 2


class _BucketHandle:
    """Retain directory ancestors for the lifetime of the CRT lock file."""

    def __init__(self, native):
        self.native = native
        self.directories = []
        self.raw_file = None
        self.sqlite_sidecar = None
        self.descriptor = None

    def fileno(self):
        if self.descriptor is None:
            raise StorageError("lifecycle bucket handle is closed")
        return self.descriptor

    def close(self):
        if self.sqlite_sidecar is not None:
            self.native.close(self.sqlite_sidecar)
            self.sqlite_sidecar = None
        if self.descriptor is not None:
            os.close(self.descriptor)
            self.descriptor = None
        if self.raw_file is not None:
            self.native.close(self.raw_file)
            self.raw_file = None
        while self.directories:
            self.native.close(self.directories[-1])
            self.directories.pop()


def _retain_lifecycle_drive(result, root, *, namespace_parent):
    native = result.native
    if native.k.GetDriveTypeW(root) != 3:
        raise StorageError("fixed local NTFS lifecycle storage required")
    drive = native.open_ancestor(root, namespace_parent=namespace_parent)
    result.directories.append(drive)
    volume = native.state(drive, True).volume
    filesystem = ctypes.create_unicode_buffer(32)
    native.checked(native.k.GetVolumeInformationByHandleW, drive, None, 0,
                   None, None, None, filesystem, len(filesystem))
    if filesystem.value != "NTFS":
        raise StorageError("fixed local NTFS lifecycle storage required")
    return volume


def open_lifecycle_lock(authority_root: Path, bucket: str):
    """Open one bounded bucket for the existing LockFileEx/retirement owner."""
    if type(bucket) is not str or not re.fullmatch(r"[0-9a-f]{3}", bucket):
        raise ValueError("exact lifecycle bucket required")
    parts = _canonical_path(os.fspath(authority_root))
    native = _LifecycleNative()
    result = _BucketHandle(native)
    try:
        volume = _retain_lifecycle_drive(result, parts[0], namespace_parent=len(parts) == 2)
        for index, name in enumerate((*parts[1:], "purge-locks"), 1):
            parent = result.directories[-1]
            private = index >= len(parts) - 1
            handle, created = native.open_member(
                parent, name, directory=True, create=private,
                # Add-file access only when the child must be made: held on the
                # app-support folder it makes glossary capture refuse ours.
                namespace_parent=index == len(parts) - 2 and not os.path.isdir(authority_root),
            )
            result.directories.append(handle)
            if native.state(handle, True).volume != volume:
                raise StorageError("lifecycle directory crossed the retained volume")
            if private:
                native.private(handle)
            if created:
                native.namespace_barrier(handle)
                native.namespace_barrier(parent)
        parent = result.directories[-1]
        result.raw_file, created = native.open_member(parent, bucket + ".lock", directory=False, create=True)
        state = native.state(result.raw_file, False)
        native.private(result.raw_file)
        if state.volume != volume or state.size != 0:
            raise StorageError("lifecycle lock must be an empty private file on the retained volume")
        if created:
            native.checked(native.k.FlushFileBuffers, result.raw_file)
            native.namespace_barrier(parent)

        import msvcrt

        result.descriptor = msvcrt.open_osfhandle(result.raw_file, os.O_RDWR | os.O_BINARY)
        result.raw_file = None  # The CRT descriptor owns this handle now.
        return result
    except BaseException as primary:
        try:
            result.close()
        except BaseException as cleanup:
            primary.add_note(f"native lifecycle custody cleanup also failed: {cleanup!r}")
            from session_lifecycle import _retain_retirement

            _retain_retirement(result, None, primary)
        raise


def _legacy_snapshot_contains(snapshot, identity):
    if snapshot[:16] != b"SQLite format 3\x00" or snapshot[18:20] != b"\x01\x01":
        raise StorageError("legacy tombstone database is not rollback-format SQLite")
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.deserialize(snapshot)
        connection.execute("PRAGMA trusted_schema=OFF")
        connection.execute("PRAGMA query_only=ON")
        definition = connection.execute(
            "SELECT sql FROM sqlite_schema WHERE name='purged_sessions' AND type='table'"
        ).fetchall()
        if definition != [(
            "CREATE TABLE purged_sessions (identity TEXT PRIMARY KEY, purged_at REAL NOT NULL)",
        )]:
            raise StorageError("legacy tombstone table definition is unsupported")
        # A stale covering index can report a row absent from the table.
        return connection.execute(
            "SELECT 1 FROM purged_sessions NOT INDEXED WHERE identity=? LIMIT 1", (identity,)
        ).fetchone() is not None


def read_legacy_tombstone(database: Path, identity: str, *, max_bytes: int) -> bool:
    """Look for a positive legacy row without changing the source namespace."""
    from session_lifecycle import _require_retirement_known, _retire_lock

    if not re.fullmatch(r"[0-9a-f]{64}", identity):
        raise ValueError("exact tombstone identity required")
    if type(max_bytes) is not int or not 100 <= max_bytes <= 256 * 1024 * 1024:
        raise ValueError("invalid legacy tombstone snapshot bound")
    parts = _canonical_path(os.fspath(database.parent))
    name = _leaf(database.name)
    _require_retirement_known()
    native = _LifecycleNative()
    custody = _BucketHandle(native)
    try:
        volume = _retain_lifecycle_drive(custody, parts[0], namespace_parent=False)
        for part in parts[1:]:
            handle, _ = native.open_member(
                custody.directories[-1], part, directory=True, create=False,
            )
            custody.directories.append(handle)
            if native.state(handle, True).volume != volume:
                raise StorageError("legacy tombstone directory crossed the retained volume")
        root = custody.directories[-1]
        native.private(root)
        main, _ = native.open_member(root, name, directory=False, create=False, frozen_read=True)
        custody.raw_file = main
        native.private(main)
        initial = native.state(main, False)
        if initial.volume != volume or not 100 <= initial.size <= max_bytes:
            raise StorageError("legacy tombstone database size or volume refused")

        def require_no_sidecars():
            for suffix in ("-journal", "-wal", "-shm"):
                sidecar, _ = native.open_member(
                    root, name + suffix, directory=False, create=False,
                    absent_ok=True, frozen_read=True,
                )
                if sidecar is not None:
                    custody.sqlite_sidecar = sidecar
                    raise StorageError("legacy tombstone SQLite sidecar requires retained recovery")

        require_no_sidecars()
        snapshot = bytearray()
        while len(snapshot) < initial.size:
            count = w.DWORD()
            length = min(initial.size - len(snapshot), 1024 * 1024)
            chunk = ctypes.create_string_buffer(length)
            native.checked(native.k.ReadFile, main, chunk, length, ctypes.byref(count), None)
            if count.value != length:
                raise StorageError("short legacy tombstone database read")
            snapshot.extend(chunk.raw)
        found = _legacy_snapshot_contains(bytes(snapshot), identity)
        require_no_sidecars()
        native.private(main)
        if native.state(main, False) != initial:
            raise StorageError("legacy tombstone database generation changed")
    except BaseException as error:
        _retire_lock(custody, primary=error, unlock=False)
        raise
    _retire_lock(custody, unlock=False)
    return found
