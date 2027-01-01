"""Purge markers on local NTFS that can also prove a session was not purged.

``authority_root`` is a directory this module (or ``open_lifecycle_lock``)
creates with a private DACL; its parent must already exist. Every directory is
held without delete sharing and refused if it is a reparse point, so "the name
is not there" is evidence. Anything else raises: callers stay fail-closed.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import re

from windows_capture_storage import StorageError, _canonical_path
from windows_lifecycle_lock import _BucketHandle, _LifecycleNative, _retain_lifecycle_drive


@contextmanager
def _bucket(authority_root: Path, identity: str):
    if type(identity) is not str or not re.fullmatch(r"[0-9a-f]{64}", identity):
        raise ValueError("exact tombstone identity required")
    parts = _canonical_path(os.fspath(authority_root))
    native = _LifecycleNative()
    custody = _BucketHandle(native)
    try:
        volume = _retain_lifecycle_drive(custody, parts[0], namespace_parent=len(parts) == 2)
        names = (*parts[1:], "purge-tombstones", identity[:3])
        for index, name in enumerate(names, 1):
            parent = custody.directories[-1]
            private = index >= len(parts) - 1  # the root and everything below
            handle, created = native.open_member(
                parent, name, directory=True, create=private,
                # Add-file access only when the root must be made: a folder another
                # thread holds without write sharing would refuse it (sharing violation).
                namespace_parent=index == len(parts) - 2 and not os.path.isdir(authority_root))
            custody.directories.append(handle)
            if native.state(handle, True).volume != volume:
                raise StorageError("tombstone directory crossed the retained volume")
            if private:
                native.private(handle)
            if created:
                native.namespace_barrier(handle)
                native.namespace_barrier(parent)
        yield native, custody, identity + ".tombstone"
    finally:
        custody.close()


def contains(authority_root: Path, identity: str) -> bool:
    """True if marked, False only if the marker is proven absent."""
    with _bucket(authority_root, identity) as (native, custody, name):
        custody.raw_file, _ = native.open_member(
            custody.directories[-1], name, directory=False, create=False,
            absent_ok=True, frozen_read=True)
        if custody.raw_file is None:
            return False
        native.state(custody.raw_file, False)
        return True


def publish(authority_root: Path, identity: str, limit: int | None = None) -> bool:
    """Mark ``identity`` purged; True if this call created the marker.

    A bucket holds at most ``limit`` markers; the caller's bucket lock keeps
    the count stable.
    """
    with _bucket(authority_root, identity) as (native, custody, name):
        parent = custody.directories[-1]
        markers = os.listdir(Path(authority_root, "purge-tombstones", identity[:3]))
        if limit is not None and name not in markers and len(markers) >= limit:
            raise StorageError("purge tombstone bucket reached bounded capacity")
        custody.raw_file, created = native.open_member(
            parent, name, directory=False, create=True)
        native.state(custody.raw_file, False)
        native.private(custody.raw_file)
        native.checked(native.k.FlushFileBuffers, custody.raw_file)
        native.namespace_barrier(parent)
        return created
