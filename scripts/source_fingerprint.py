#!/usr/bin/env python3
"""Compute Malbit's privacy-preserving source-tree fingerprint.

The digest covers every tracked or untracked, non-ignored source entry in the
current worktree.  A tracked deletion is a first-class entry rather than an
attempt to read a path which no longer exists: its tombstone binds the path and
the exact index entry that was deleted.  Regenerable build output and well-known
secret-bearing files are deliberately excluded.  Only the aggregate digest and
counts are printed; the inventory itself never leaves the process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath


SCHEMA = "malbit-source-fingerprint-v1"
MAX_FILES = 100_000
MAX_BYTES = 512 * 1024 * 1024

# These are regenerable/output/private-data trees, not source inputs.  Most are
# gitignored already; keeping the policy explicit prevents a future negation in
# .gitignore from silently pulling local evidence or outputs into provenance.
EXCLUDED_COMPONENTS = frozenset(
    {
        ".claude",
        ".git",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "coverage",
        "daily_journey",
        "dist",
        "htmlcov",
        "node_modules",
        "recordings",
        "recovery",
        "release-artifacts",
        "review",
        "target",
    }
)
EXCLUDED_PREFIXES = (
    ".context/",
    "eval/cache/",
    "eval/data/",
    "eval/private/",
    "eval/results/",
    "eval/runs/",
    "eval/thermal/",
    "eval/tts_cache/",
    "learning/derived/",
    "learning/reports/",
    "learning/state/",
    "sidecar/models/",
    "src-tauri/bundle-helpers/",
    "src-tauri/resources/",
    "training/adapters/",
    "training/colab/",
    "training/data/",
    "training/dataset/",
    "training/meetings/",
    "training/raw/",
)
SECRET_BASENAMES = frozenset(
    {
        ".env",
        "credentials",
        "credentials.json",
        "id_dsa",
        "id_ed25519",
        "id_rsa",
        "secrets.json",
    }
)
SECRET_SUFFIXES = (".key", ".p12", ".pem", ".pfx")


class FingerprintError(RuntimeError):
    pass


@dataclass(frozen=True)
class _SourceEntry:
    path: str
    deleted_index_entry: bytes | None


_STABLE_DIRECTORY_FIELDS = (
    "st_dev",
    "st_ino",
    "st_mode",
    "st_nlink",
    "st_size",
    "st_mtime_ns",
    "st_ctime_ns",
)
_STABLE_ENTRY_FIELDS = _STABLE_DIRECTORY_FIELDS


def _directory_identity(value: os.stat_result) -> tuple[int, ...]:
    return tuple(getattr(value, field) for field in _STABLE_DIRECTORY_FIELDS)


def _entry_identity(value: os.stat_result) -> tuple[int, ...]:
    return tuple(getattr(value, field) for field in _STABLE_ENTRY_FIELDS)


def _is_source(path: str) -> bool:
    posix = PurePosixPath(path)
    parts = posix.parts
    if not parts or path.startswith("/") or ".." in parts:
        raise FingerprintError("git returned an unsafe source path")
    if any(part in EXCLUDED_COMPONENTS for part in parts):
        return False
    if any(path.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
        return False
    basename = parts[-1].casefold()
    if basename in SECRET_BASENAMES or basename.startswith(".env."):
        return False
    if basename.endswith(SECRET_SUFFIXES) or "private-key" in basename:
        return False
    return True


def _git_paths(repo: Path, *args: str) -> list[str]:
    try:
        result = subprocess.run(
            ["git", "-C", os.fspath(repo), "ls-files", "-z", *args],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise FingerprintError("cannot enumerate source inputs with git") from exc
    raw_paths = result.stdout.split(b"\0")
    if raw_paths and raw_paths[-1] == b"":
        raw_paths.pop()
    try:
        paths = [raw.decode("utf-8", "strict") for raw in raw_paths]
    except UnicodeDecodeError as exc:
        raise FingerprintError("source paths must be valid UTF-8") from exc
    if len(paths) != len(set(paths)):
        raise FingerprintError("git returned duplicate source paths")
    return paths


def _index_entries(repo: Path) -> dict[str, bytes]:
    """Return canonical stage-zero index identities keyed by UTF-8 path."""
    try:
        result = subprocess.run(
            ["git", "-C", os.fspath(repo), "ls-files", "-z", "--cached", "--stage"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise FingerprintError("cannot enumerate source inputs with git") from exc
    records = result.stdout.split(b"\0")
    if records and records[-1] == b"":
        records.pop()
    entries: dict[str, bytes] = {}
    for record in records:
        try:
            metadata, raw_path = record.split(b"\t", 1)
            mode, object_id, stage = metadata.split(b" ", 2)
            path = raw_path.decode("utf-8", "strict")
        except (ValueError, UnicodeDecodeError) as exc:
            raise FingerprintError("git returned an invalid index entry") from exc
        if stage != b"0":
            raise FingerprintError("source index contains an unresolved merge entry")
        if (
            not mode.isdigit()
            or not object_id
            or any(byte not in b"0123456789abcdef" for byte in object_id)
        ):
            raise FingerprintError("git returned an invalid index entry")
        if path in entries:
            raise FingerprintError("git returned duplicate index paths")
        # The canonical identity deliberately excludes the path because the
        # enclosing fingerprint record already length-prefixes and binds it.
        entries[path] = mode + b" " + object_id
    return entries


def _inventory(repo: Path) -> list[_SourceEntry]:
    paths = _git_paths(repo, "--cached", "--others", "--exclude-standard")
    deleted = set(_git_paths(repo, "--deleted"))
    index_entries = _index_entries(repo)
    if not deleted.issubset(index_entries):
        raise FingerprintError("git reported a deletion without an index entry")
    selected: list[_SourceEntry] = []
    for path in paths:
        if not _is_source(path):
            continue
        selected.append(
            _SourceEntry(
                path=path,
                deleted_index_entry=index_entries[path] if path in deleted else None,
            )
        )
    selected.sort(key=lambda entry: entry.path.encode())
    if not selected:
        raise FingerprintError("source inventory is empty")
    if len(selected) > MAX_FILES:
        raise FingerprintError(f"source inventory exceeds {MAX_FILES} files")
    return selected


def _record_directory(
    identities: dict[str, tuple[int, ...]], relative: str, value: os.stat_result
) -> None:
    if not stat.S_ISDIR(value.st_mode):
        raise FingerprintError("source path parent is not a directory")
    identity = _directory_identity(value)
    previous = identities.setdefault(relative, identity)
    if previous != identity:
        raise FingerprintError("source directory changed while fingerprinting")


def _validate_open_chain(
    descriptors: list[int],
    links: list[tuple[int, str, int, tuple[int, ...]]],
    root_expected: tuple[int, ...],
) -> None:
    for index, descriptor in enumerate(descriptors):
        current = os.fstat(descriptor)
        if not stat.S_ISDIR(current.st_mode):
            raise FingerprintError("source path parent is not a directory")
        if index == 0 and _directory_identity(current) != root_expected:
            raise FingerprintError("source directory changed while fingerprinting")
    for parent_index, component, child_index, expected in links:
        try:
            reachable = os.stat(
                component,
                dir_fd=descriptors[parent_index],
                follow_symlinks=False,
            )
        except OSError as exc:
            raise FingerprintError("source directory changed while fingerprinting") from exc
        opened = os.fstat(descriptors[child_index])
        if _directory_identity(opened) != expected or _directory_identity(reachable) != expected:
            raise FingerprintError("source directory changed while fingerprinting")


def _open_parent(
    repo_descriptor: int,
    relative: str,
    directory_identities: dict[str, tuple[int, ...]],
) -> tuple[list[int], str, list[tuple[int, str, int, tuple[int, ...]]]]:
    """Open every parent without following a component outside the repo."""
    parts = PurePosixPath(relative).parts
    descriptors = [os.dup(repo_descriptor)]
    links: list[tuple[int, str, int, tuple[int, ...]]] = []
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        _record_directory(directory_identities, "", os.fstat(descriptors[0]))
        prefix: list[str] = []
        for component in parts[:-1]:
            parent_index = len(descriptors) - 1
            next_descriptor = os.open(component, flags, dir_fd=descriptors[parent_index])
            opened = os.fstat(next_descriptor)
            prefix.append(component)
            relative_parent = "/".join(prefix)
            _record_directory(directory_identities, relative_parent, opened)
            descriptors.append(next_descriptor)
            links.append(
                (
                    parent_index,
                    component,
                    len(descriptors) - 1,
                    _directory_identity(opened),
                )
            )
        return descriptors, parts[-1], links
    except FingerprintError:
        for descriptor in reversed(descriptors):
            os.close(descriptor)
        raise
    except OSError as exc:
        for descriptor in reversed(descriptors):
            os.close(descriptor)
        raise FingerprintError("source path has a missing or unsafe parent") from exc


def _verify_deleted(
    repo_descriptor: int,
    relative: str,
    directory_identities: dict[str, tuple[int, ...]],
) -> None:
    """Verify absence without ever following an obstructing parent symlink."""
    parts = PurePosixPath(relative).parts
    descriptors = [os.dup(repo_descriptor)]
    links: list[tuple[int, str, int, tuple[int, ...]]] = []
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        _record_directory(directory_identities, "", os.fstat(descriptors[0]))
        prefix: list[str] = []
        for component in parts[:-1]:
            parent_index = len(descriptors) - 1
            try:
                next_descriptor = os.open(component, flags, dir_fd=descriptors[parent_index])
            except FileNotFoundError:
                _validate_open_chain(descriptors, links, directory_identities[""])
                return
            except OSError as exc:
                raise FingerprintError("deleted source path has an unsafe parent") from exc
            opened = os.fstat(next_descriptor)
            descriptors.append(next_descriptor)
            prefix.append(component)
            _record_directory(directory_identities, "/".join(prefix), opened)
            links.append(
                (
                    parent_index,
                    component,
                    len(descriptors) - 1,
                    _directory_identity(opened),
                )
            )
        try:
            os.stat(parts[-1], dir_fd=descriptors[-1], follow_symlinks=False)
        except FileNotFoundError:
            _validate_open_chain(descriptors, links, directory_identities[""])
            return
        except OSError as exc:
            raise FingerprintError("cannot verify a deleted source input") from exc
        raise FingerprintError("source inventory changed while fingerprinting")
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def _revalidate_directories(repo_descriptor: int, identities: dict[str, tuple[int, ...]]) -> None:
    for relative, expected in sorted(identities.items(), key=lambda item: item[0].encode()):
        if not relative:
            if _directory_identity(os.fstat(repo_descriptor)) != expected:
                raise FingerprintError("source directory changed while fingerprinting")
            continue
        parts = PurePosixPath(relative).parts
        descriptor = os.dup(repo_descriptor)
        flags = os.O_RDONLY
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        if hasattr(os, "O_DIRECTORY"):
            flags |= os.O_DIRECTORY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            for component in parts:
                next_descriptor = os.open(component, flags, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = next_descriptor
            if _directory_identity(os.fstat(descriptor)) != expected:
                raise FingerprintError("source directory changed while fingerprinting")
        except FingerprintError:
            raise
        except OSError as exc:
            raise FingerprintError("source directory changed while fingerprinting") from exc
        finally:
            os.close(descriptor)


def _revalidate_entries(
    repo_descriptor: int,
    entries: dict[str, tuple[bytes, tuple[int, ...]] | None],
    directory_identities: dict[str, tuple[int, ...]],
) -> None:
    for relative, expected in sorted(entries.items(), key=lambda item: item[0].encode()):
        if expected is None:
            _verify_deleted(repo_descriptor, relative, directory_identities)
            continue
        expected_kind, expected_identity = expected
        descriptors, name, links = _open_parent(repo_descriptor, relative, directory_identities)
        try:
            try:
                current = os.stat(name, dir_fd=descriptors[-1], follow_symlinks=False)
            except OSError as exc:
                raise FingerprintError("source input changed while fingerprinting") from exc
            current_kind = (
                b"symlink"
                if stat.S_ISLNK(current.st_mode)
                else b"file"
                if stat.S_ISREG(current.st_mode)
                else b"other"
            )
            if current_kind != expected_kind or _entry_identity(current) != expected_identity:
                raise FingerprintError("source input changed while fingerprinting")
            _validate_open_chain(descriptors, links, directory_identities[""])
        finally:
            for descriptor in reversed(descriptors):
                os.close(descriptor)


def _regular_payload(
    parent_descriptor: int, name: str, expected: os.stat_result
) -> tuple[bytes, tuple[int, ...]]:
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(name, flags, dir_fd=parent_descriptor)
        try:
            opened = os.fstat(descriptor)
            if not stat.S_ISREG(opened.st_mode):
                raise FingerprintError("source inventory contains a non-file entry")
            if opened.st_nlink != 1:
                raise FingerprintError("source inventory contains a hard-linked file")
            if (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino):
                raise FingerprintError("source input changed while fingerprinting")
            chunks: list[bytes] = []
            while True:
                chunk = os.read(descriptor, 1024 * 1024)
                if not chunk:
                    break
                chunks.append(chunk)
            after = os.fstat(descriptor)
            try:
                path_after = os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
            except OSError as exc:
                raise FingerprintError("source input changed while fingerprinting") from exc
            stable_fields = (
                "st_dev",
                "st_ino",
                "st_mode",
                "st_nlink",
                "st_size",
                "st_mtime_ns",
                "st_ctime_ns",
            )
            if any(getattr(opened, field) != getattr(after, field) for field in stable_fields):
                raise FingerprintError("source input changed while fingerprinting")
            if any(getattr(after, field) != getattr(path_after, field) for field in stable_fields):
                raise FingerprintError("source input changed while fingerprinting")
            return b"".join(chunks), _entry_identity(after)
        finally:
            os.close(descriptor)
    except FingerprintError:
        raise
    except OSError as exc:
        raise FingerprintError("cannot read a source input") from exc


def _symlink_payload(
    parent_descriptor: int, name: str, expected: os.stat_result
) -> tuple[bytes, tuple[int, ...]]:
    if expected.st_nlink != 1:
        raise FingerprintError("source inventory contains a hard-linked symlink")
    try:
        payload = os.readlink(name, dir_fd=parent_descriptor).encode("utf-8", "strict")
        after = os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
    except (OSError, UnicodeError) as exc:
        raise FingerprintError("cannot read a source input") from exc
    stable_fields = (
        "st_dev",
        "st_ino",
        "st_mode",
        "st_nlink",
        "st_size",
        "st_mtime_ns",
        "st_ctime_ns",
    )
    if any(getattr(expected, field) != getattr(after, field) for field in stable_fields):
        raise FingerprintError("source input changed while fingerprinting")
    return payload, _entry_identity(after)


class _WindowsSourceAPI:
    """Native read-only handles; never substitute pathname payload reads."""

    def __init__(self, kernel=None, last_error=None):
        import ctypes

        self.ctypes = ctypes
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True) if kernel is None else kernel
        self.last_error = ctypes.get_last_error if last_error is None else last_error
        handle, dword = ctypes.c_void_p, ctypes.c_uint32

        class Basic(ctypes.Structure):
            _fields_ = [
                (name, ctypes.c_int64) for name in ("creation", "access", "write", "change")
            ] + [("attributes", dword)]

        class Standard(ctypes.Structure):
            _fields_ = [
                ("allocation", ctypes.c_int64),
                ("size", ctypes.c_int64),
                ("nlink", dword),
                ("delete_pending", ctypes.c_ubyte),
                ("directory", ctypes.c_ubyte),
            ]

        class FileId(ctypes.Structure):
            _fields_ = [("volume", ctypes.c_uint64), ("file_id", ctypes.c_ubyte * 16)]

        self.Basic, self.Standard, self.FileId = Basic, Standard, FileId
        self.invalid = handle(-1).value
        self.kernel.CreateFileW.argtypes = [
            ctypes.c_wchar_p,
            dword,
            dword,
            handle,
            dword,
            dword,
            handle,
        ]
        self.kernel.CreateFileW.restype = handle
        self.kernel.GetFileInformationByHandleEx.argtypes = [handle, ctypes.c_int, handle, dword]
        self.kernel.GetFileInformationByHandleEx.restype = ctypes.c_int
        self.kernel.GetFileType.argtypes = [handle]
        self.kernel.GetFileType.restype = dword
        self.kernel.ReadFile.argtypes = [handle, handle, dword, ctypes.POINTER(dword), handle]
        self.kernel.ReadFile.restype = ctypes.c_int
        self.kernel.CloseHandle.argtypes = [handle]
        self.kernel.CloseHandle.restype = ctypes.c_int

    def _error(self):
        error = self.last_error()
        # Only these two native errors establish absence, never access/share
        # failure or a guessed errno from a different operation.
        if error in (2, 3):
            raise FileNotFoundError(error, "native source name absent")
        raise OSError(error, "native source handle operation refused")

    def open(self, path, directory):
        flags = 0x00200000  # FILE_FLAG_OPEN_REPARSE_POINT
        if directory:
            flags |= 0x02000000  # FILE_FLAG_BACKUP_SEMANTICS
        value = self.kernel.CreateFileW(str(path), 0x80000000, 0x1, None, 3, flags, None)
        # GENERIC_READ, FILE_SHARE_READ only, OPEN_EXISTING; NULL security
        # attributes are noninheritable. No write/delete sharing or privileges.
        if value is None or value == self.invalid:
            self._error()
        return value

    def info(self, handle):
        values = []
        for kind, structure in ((0, self.Basic), (1, self.Standard), (18, self.FileId)):
            value = structure()
            if not self.kernel.GetFileInformationByHandleEx(
                handle, kind, self.ctypes.byref(value), self.ctypes.sizeof(value)
            ):
                self._error()
            values.append(value)
        basic, standard, file_id = values
        return dict(
            volume=file_id.volume,
            file_id=bytes(file_id.file_id),
            attributes=basic.attributes,
            directory=bool(standard.directory),
            delete_pending=bool(standard.delete_pending),
            nlink=standard.nlink,
            size=standard.size,
            creation=basic.creation,
            write=basic.write,
            change=basic.change,
            file_type=self.kernel.GetFileType(handle),
        )

    def read(self, handle, maximum):
        buffer = self.ctypes.create_string_buffer(maximum)
        count = self.ctypes.c_uint32()
        if not self.kernel.ReadFile(handle, buffer, maximum, self.ctypes.byref(count), None):
            self._error()
        return buffer.raw[: count.value]

    def executable(self, path):
        # Metadata only, under the already-retained non-reparse ancestry and
        # file handle. Preserve this platform's current executable-mode bit.
        return bool(os.stat(path, follow_symlinks=False).st_mode & 0o111)

    def close(self, handle):
        if not self.kernel.CloseHandle(handle):
            self._error()


def _windows_component(component: str) -> None:
    try:
        encoded = component.encode("utf-16-le", "strict")
        component.encode("utf-8", "strict")
    except UnicodeError as exc:
        raise FingerprintError("Windows source name encoding refused") from exc
    reserved = {"CON", "PRN", "AUX", "NUL", "CLOCK$"}
    reserved |= {prefix + digit for prefix in ("COM", "LPT") for digit in "123456789¹²³"}
    if (
        not component
        or component in (".", "..")
        or component[-1:] in (".", " ")
        or any(ord(char) < 32 or char in '<>:"/\\|?*' for char in component)
        or component.split(".", 1)[0].rstrip(" ").upper() in reserved
        or len(encoded) > 510
    ):
        raise FingerprintError("unsafe Windows source name")


def _windows_root(repo) -> PureWindowsPath:
    root = PureWindowsPath(repo)
    if (
        not root.is_absolute()
        or len(root.drive) != 2
        or root.drive[1] != ":"
        or not root.drive[0].isascii()
        or not root.drive[0].isalpha()
    ):
        raise FingerprintError("Windows source root requires an ordinary absolute drive path")
    for component in root.parts[1:]:
        _windows_component(component)
    return root


def _windows_git_root(repo):
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return _windows_root(result.stdout.decode("utf-8", "strict").strip())
    except (OSError, subprocess.CalledProcessError, UnicodeError) as exc:
        raise FingerprintError("cannot identify Windows source git root") from exc


class _WindowsSourceTree:
    def __init__(self, root, api):
        self.root, self.api = root, api
        self.nodes = {}
        self.handles = []
        self.identities = {}

    @staticmethod
    def check_info(info, directory):
        # Reparse/device/offline/cloud-recall inputs are not the supported
        # Windows source surface. No implicit recall or target following.
        forbidden = 0x400 | 0x40 | 0x1000 | 0x40000 | 0x400000
        if (
            info["file_type"] != 1
            or info["directory"] is not directory
            or bool(info["attributes"] & 0x10) is not directory
            or info["attributes"] & forbidden
            or info["delete_pending"]
            or not info["volume"]
            or len(info["file_id"]) != 16
            or not any(info["file_id"])
            or info["size"] < 0
            or (not directory and info["nlink"] != 1)
        ):
            raise FingerprintError("unsafe Windows source handle metadata")

    def retain(self, path, directory):
        key = str(path).casefold()
        if key in self.nodes:
            node = self.nodes[key]
            if node[3] is not directory:
                raise FingerprintError("Windows source entry changed type")
            return node
        handle = self.api.open(path, directory)
        try:
            info = self.api.info(handle)
            self.check_info(info, directory)
            identity = (info["volume"], info["file_id"])
            if identity in self.identities and self.identities[identity] != key:
                raise FingerprintError("Windows source names alias the same native entry")
            node = (path, handle, info, directory)
            self.handles.append(handle)
        except BaseException as primary:
            try:
                self.api.close(handle)
            except BaseException as cleanup:
                primary.add_note("native source close also failed: " + type(cleanup).__name__)
            raise
        self.nodes[key] = node
        self.identities[identity] = key
        return node

    def validate(self, node):
        path, handle, expected, directory = node
        # A folder above the source root is not fingerprinted content, and any
        # program may add a file to it (the user profile, the Desktop), which
        # moves its size and times. Its identity and kind must still match.
        moving = ("size", "write", "change") if path in self.root.parents else ()

        def view(info):
            return {key: value for key, value in info.items() if key not in moving}

        if view(self.api.info(handle)) != view(expected):
            raise FingerprintError("Windows held source input changed")
        reachable = self.api.open(path, directory)
        try:
            if view(self.api.info(reachable)) != view(expected):
                raise FingerprintError("Windows named source input changed")
        finally:
            self.api.close(reachable)

    def chain(self, path):
        for ancestor in (*reversed(path.parents), path):
            node = self.nodes.get(str(ancestor).casefold())
            if node is None:
                raise FingerprintError("Windows source ancestor was not retained")
            self.validate(node)

    def anchor(self):
        for ancestor in (*reversed(self.root.parents), self.root):
            self.retain(ancestor, True)
        self.chain(self.root)

    def parent(self, relative, deleted=False):
        parts = PurePosixPath(relative).parts
        path = self.root
        for component in parts[:-1]:
            path /= component
            try:
                self.retain(path, True)
            except FileNotFoundError as error:
                if error.errno not in (2, 3):
                    raise
                if deleted:
                    self.chain(path.parent)
                    return None
                raise
        self.chain(path)
        return path / parts[-1]

    def absent(self, relative):
        path = self.parent(relative, deleted=True)
        if path is None:
            return
        try:
            handle = self.api.open(path, False)
        except FileNotFoundError as error:
            if error.errno not in (2, 3):
                raise
            self.chain(path.parent)
            return
        else:
            self.api.close(handle)
            raise FingerprintError("Windows deleted source input is now present")

    def payload(self, relative, remaining):
        path = self.parent(relative)
        node = self.retain(path, False)
        self.chain(path)
        chunks, count = [], 0
        while True:
            chunk = self.api.read(node[1], min(1024 * 1024, remaining - count + 1))
            if not chunk:
                break
            count += len(chunk)
            if count > remaining:
                raise FingerprintError(f"source inventory exceeds {MAX_BYTES} bytes")
            chunks.append(chunk)
        executable = self.api.executable(path)
        self.chain(path)
        if count != node[2]["size"]:
            raise FingerprintError("Windows source payload length changed")
        return b"".join(chunks), executable

    def close(self, primary):
        errors = []
        for handle in reversed(self.handles):
            try:
                self.api.close(handle)
            except BaseException as error:
                errors.append(type(error).__name__)
        self.handles.clear()
        if errors:
            if primary is not None:
                primary.add_note("native source cleanup failures: " + ",".join(errors))
            else:
                raise FingerprintError("cannot close Windows source handles")


def _windows_fingerprint(repo, *, api=None, inventory=None, git_root=None):
    root = _windows_root(repo)
    api = _WindowsSourceAPI() if api is None else api
    inventory = _inventory if inventory is None else inventory
    git_root = _windows_git_root if git_root is None else git_root
    tree, primary = _WindowsSourceTree(root, api), None
    git_tree = None
    try:
        tree.anchor()
        reported_root = _windows_root(git_root(root))
        if reported_root != root:
            # Git may expand an ordinary 8.3 ancestor. A spelling change is
            # accepted only through separately held, equally strict ancestry
            # and the exact already-admitted native root metadata.
            git_tree = _WindowsSourceTree(reported_root, api)
            git_tree.anchor()
            if (
                git_tree.nodes[str(reported_root).casefold()][2]
                != tree.nodes[str(root).casefold()][2]
            ):
                raise FingerprintError("Windows source git root differs from held root")
        entries = inventory(root)
        if not entries or len(entries) > MAX_FILES:
            raise FingerprintError("Windows source inventory count refused")
        seen = set()
        for entry in entries:
            parts = PurePosixPath(entry.path).parts
            if not parts or entry.path != "/".join(parts):
                raise FingerprintError("unsafe Windows source relative path")
            for component in parts:
                _windows_component(component)
            key = entry.path.casefold()
            if key in seen:
                raise FingerprintError("Windows source inventory case collision")
            seen.add(key)
        if entries != sorted(entries, key=lambda entry: entry.path.encode("utf-8")):
            raise FingerprintError("Windows source inventory order changed")
        digest, byte_count = hashlib.sha256(SCHEMA.encode("ascii") + b"\0"), 0
        for entry in entries:
            encoded_path = entry.path.encode("utf-8")
            if entry.deleted_index_entry is not None:
                kind, payload, executable = b"deleted", entry.deleted_index_entry, False
                tree.absent(entry.path)
            else:
                kind = b"file"
                payload, executable = tree.payload(entry.path, MAX_BYTES - byte_count)
            byte_count += len(payload)
            if byte_count > MAX_BYTES:
                raise FingerprintError(f"source inventory exceeds {MAX_BYTES} bytes")
            digest.update(len(encoded_path).to_bytes(8, "big"))
            digest.update(encoded_path)
            digest.update(len(kind).to_bytes(1, "big"))
            digest.update(kind)
            digest.update(b"\x01" if executable else b"\x00")
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(hashlib.sha256(payload).digest())
        if inventory(root) != entries:
            raise FingerprintError("source inventory changed while fingerprinting")
        # Native entry/ancestor and absence checks are the final validation,
        # after git's second inventory, not a directory-only validation tail.
        for node in tree.nodes.values():
            tree.validate(node)
        if git_tree is not None:
            for node in git_tree.nodes.values():
                git_tree.validate(node)
        for entry in entries:
            if entry.deleted_index_entry is not None:
                tree.absent(entry.path)
        return dict(
            schema=SCHEMA, sha256=digest.hexdigest(), file_count=len(entries), byte_count=byte_count
        )
    except BaseException as error:
        primary = error
        if isinstance(error, OSError):
            raise FingerprintError("cannot capture Windows source handles safely") from error
        raise
    finally:
        try:
            if git_tree is not None:
                git_tree.close(primary)
        finally:
            tree.close(primary)


def fingerprint(repo: Path) -> dict[str, int | str]:
    if os.name == "nt":
        return _windows_fingerprint(repo)
    repo = repo.resolve(strict=True)
    root_flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        root_flags |= os.O_CLOEXEC
    if hasattr(os, "O_DIRECTORY"):
        root_flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        root_flags |= os.O_NOFOLLOW
    try:
        repo_descriptor = os.open(repo, root_flags)
    except OSError as exc:
        raise FingerprintError("cannot open source repository safely") from exc
    root_identity = os.fstat(repo_descriptor)
    directory_identities = {"": _directory_identity(root_identity)}
    entry_identities: dict[str, tuple[bytes, tuple[int, ...]] | None] = {}
    digest = hashlib.sha256()
    digest.update(SCHEMA.encode("ascii") + b"\0")
    byte_count = 0
    try:
        entries = _inventory(repo)
        for entry in entries:
            relative = entry.path
            encoded_path = relative.encode("utf-8")
            if entry.deleted_index_entry is not None:
                # Bind both the absence and the exact index object/mode which is
                # absent. This also distinguishes a delete from an empty file and
                # prevents staged-content changes underneath a deletion from being
                # invisible to the candidate identity.
                kind = b"deleted"
                payload = entry.deleted_index_entry
                executable = False
                _verify_deleted(repo_descriptor, relative, directory_identities)
                entry_identities[relative] = None
            else:
                descriptors, name, links = _open_parent(
                    repo_descriptor, relative, directory_identities
                )
                parent_descriptor = descriptors[-1]
                try:
                    try:
                        metadata = os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
                    except OSError as exc:
                        # It was present in the inventory snapshot and then vanished:
                        # unlike a snapshot-classified tracked deletion, this is a
                        # capture race or missing current input and must fail closed.
                        raise FingerprintError("cannot read a source input") from exc
                    if stat.S_ISLNK(metadata.st_mode):
                        kind = b"symlink"
                        payload, stable_identity = _symlink_payload(
                            parent_descriptor, name, metadata
                        )
                        executable = False
                    elif stat.S_ISREG(metadata.st_mode):
                        kind = b"file"
                        payload, stable_identity = _regular_payload(
                            parent_descriptor, name, metadata
                        )
                        executable = bool(metadata.st_mode & 0o111)
                    else:
                        raise FingerprintError("source inventory contains a non-file entry")
                    entry_identities[relative] = (kind, stable_identity)
                    _validate_open_chain(descriptors, links, directory_identities[""])
                finally:
                    for descriptor in reversed(descriptors):
                        os.close(descriptor)
            byte_count += len(payload)
            if byte_count > MAX_BYTES:
                raise FingerprintError(f"source inventory exceeds {MAX_BYTES} bytes")
            # Length-prefix every variable field. Include current executable mode
            # because it affects scripts/helpers without changing their bytes.
            digest.update(len(encoded_path).to_bytes(8, "big"))
            digest.update(encoded_path)
            digest.update(len(kind).to_bytes(1, "big"))
            digest.update(kind)
            digest.update(b"\x01" if executable else b"\x00")
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(hashlib.sha256(payload).digest())
        # Re-enumerate after all reads. This detects creation, deletion, rename,
        # index, and ignore-policy races across the capture as a whole.
        if _inventory(repo) != entries:
            raise FingerprintError("source inventory changed while fingerprinting")
        _revalidate_directories(repo_descriptor, directory_identities)
        # This comprehensive file/symlink/deletion pass must be the last
        # validation operation. Its no-follow chains also revalidate every
        # parent, avoiding a directory-only tail where file bytes could change.
        _revalidate_entries(repo_descriptor, entry_identities, directory_identities)
        try:
            root_after = repo.stat()
        except OSError as exc:
            raise FingerprintError("source repository changed while fingerprinting") from exc
        if (root_after.st_dev, root_after.st_ino) != (
            root_identity.st_dev,
            root_identity.st_ino,
        ):
            raise FingerprintError("source repository changed while fingerprinting")
        return {
            "schema": SCHEMA,
            "sha256": digest.hexdigest(),
            "file_count": len(entries),
            "byte_count": byte_count,
        }
    finally:
        os.close(repo_descriptor)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        value = fingerprint(args.repo)
    except FingerprintError as exc:
        print(f"source fingerprint failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(value, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
