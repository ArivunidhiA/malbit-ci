"""Small OS mechanisms consumed by the shared sidecar."""
from __future__ import annotations

import ctypes
import sys
import re
import subprocess
from pathlib import Path


def clone_file_descriptor(source_fd: int, parent_fd: int, name: str) -> bool:
    """Clone into an absent directory entry, or report unsupported transport."""
    import errno
    import os

    if sys.platform != "darwin":
        return False
    native = getattr(ctypes.CDLL(None, use_errno=True), "fclonefileat", None)
    if native is None:
        return False
    native.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    native.restype = ctypes.c_int
    if native(source_fd, parent_fd, os.fsencode(name), 0) == 0:
        return True
    error = ctypes.get_errno()
    if error in {errno.EXDEV, errno.ENOTSUP, errno.ENOSYS}:
        return False
    raise OSError(error, os.strerror(error))


def unix_peer_uid(stream) -> int:
    """Kernel-reported effective UID of the connected Unix stream peer."""
    import os
    import socket
    import struct

    if stream.family != socket.AF_UNIX or stream.type != socket.SOCK_STREAM:
        raise OSError("peer credentials require a Unix stream")
    if sys.platform == "darwin":
        native = ctypes.CDLL(None, use_errno=True).getpeereid
        native.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
        native.restype = ctypes.c_int
        uid, gid = ctypes.c_uint(), ctypes.c_uint()
        if native(stream.fileno(), ctypes.byref(uid), ctypes.byref(gid)) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return int(uid.value)
    if sys.platform.startswith("linux"):
        credentials = stream.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        _pid, uid, _gid = struct.unpack("3i", credentials)
        return uid
    raise OSError("Unix peer credentials are unavailable on this platform")


def adopt_replay_listener(value: str, port: int, support: Path):
    """Adopt only an unconnected macOS server socket already bound to loopback."""
    import errno
    import os
    import socket
    import stat

    if sys.platform != "darwin":
        raise OSError("Inherited source replay listener is supported only on macOS")
    info = support.stat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise ValueError("Replay listener requires a private replay support directory")
    fd = int(value)
    if fd < 3 or str(fd) != value:
        raise ValueError("Invalid replay listener descriptor")
    listener = socket.socket(fileno=fd)
    try:
        listener.set_inheritable(False)
        if (
            listener.family != socket.AF_INET
            or listener.type != socket.SOCK_STREAM
            or listener.getsockname() != ("127.0.0.1", port)
        ):
            raise ValueError("Replay listener requires the configured IPv4 loopback endpoint")
        # macOS doesn't expose SO_ACCEPTCONN via getsockopt; asyncio takes
        # responsibility for listen() on the already-bound server socket.
        try:
            listener.getpeername()
        except OSError as error:
            if error.errno != errno.ENOTCONN:
                raise
        else:
            raise ValueError("Replay listener refuses a connected socket")
        return listener
    except BaseException:
        listener.close()
        raise


def available_memory_bytes() -> int | None:
    """Current allocation headroom, or None when the OS cannot measure it.

    This is observation only: callers must not evict the resident ASR model.
    macOS reports free host pages (a conservative lower bound), Linux MemAvailable,
    and Windows physical headroom (not a claim about dedicated GPU VRAM).
    """
    try:
        if sys.platform == "darwin":
            # os_proc_available_memory is API_UNAVAILABLE(macos) and returns
            # zero for this sidecar. Do not report that as measured headroom.
            result = subprocess.run(
                ["/usr/bin/vm_stat"], capture_output=True, text=True,
                check=True, timeout=1,
            )
            page_size = re.search(r"page size of (\d+) bytes", result.stdout)
            free_pages = re.search(r"Pages free:\s+(\d+)", result.stdout)
            if page_size is None or free_pages is None:
                return None
            return int(page_size.group(1)) * int(free_pages.group(1))
        if sys.platform == "win32":
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in (
                        "total_physical", "available_physical", "total_pagefile",
                        "available_pagefile", "total_virtual", "available_virtual", "extended",
                    )
                ]
            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return int(status.available_physical)
        if sys.platform.startswith("linux"):
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (AttributeError, OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


def _macos_backup_exclusion_persisted(path: Path) -> bool:
    import plistlib

    path = path.absolute()
    try:
        marker = subprocess.check_output(
            ["/usr/bin/xattr", "-px", "com.apple.metadata:com_apple_backup_excludeItem", str(path)],
            stderr=subprocess.DEVNULL, timeout=3,
        )
        raw = bytes.fromhex(marker.decode("ascii"))
        # tmutil can report inherited exclusion. Require the directory's own
        # marker in the format written by CoreFoundation as well.
        if not raw.startswith(b"bplist00") or plistlib.loads(raw) != "com.apple.backupd":
            return False
        status = subprocess.check_output(
            ["/usr/bin/tmutil", "isexcluded", str(path)], stderr=subprocess.DEVNULL, timeout=3,
        )
        return status.startswith(b"[Excluded]")
    except (OSError, ValueError, plistlib.InvalidFileException, subprocess.SubprocessError):
        return False


def _exclude_from_macos_backup(path: Path) -> None:
    """Set and read back the OS backup exclusion resource property."""
    import os
    core = ctypes.CDLL('/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation')
    core.CFURLCreateFromFileSystemRepresentation.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_ubyte]
    core.CFURLCreateFromFileSystemRepresentation.restype = ctypes.c_void_p
    core.CFURLSetResourcePropertyForKey.argtypes = [ctypes.c_void_p] * 4
    core.CFURLSetResourcePropertyForKey.restype = ctypes.c_ubyte
    core.CFURLCopyResourcePropertyForKey.argtypes = [ctypes.c_void_p] * 4
    core.CFURLCopyResourcePropertyForKey.restype = ctypes.c_ubyte
    core.CFEqual.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    core.CFEqual.restype = ctypes.c_ubyte
    core.CFRelease.argtypes = [ctypes.c_void_p]
    key = ctypes.c_void_p.in_dll(core, 'kCFURLIsExcludedFromBackupKey')
    truth = ctypes.c_void_p.in_dll(core, 'kCFBooleanTrue')
    encoded = os.fsencode(path)
    url = core.CFURLCreateFromFileSystemRepresentation(None, encoded, len(encoded), True)
    if not url:
        raise OSError('cannot create private data root URL')
    value = ctypes.c_void_p()
    try:
        if not core.CFURLSetResourcePropertyForKey(url, key, truth, None):
            raise OSError('cannot exclude private data root from backup')
        # A fresh URL forces the read to the backing store, not the set cache.
        core.CFRelease(url)
        url = core.CFURLCreateFromFileSystemRepresentation(None, encoded, len(encoded), True)
        verified = (url and core.CFURLCopyResourcePropertyForKey(url, key, ctypes.byref(value), None)
                    and value.value and core.CFEqual(value, truth))
        # On some sandboxed hosts the property API misreports a successful set.
        # Verify both independent on-disk evidence and Time Machine's decision.
        if not verified and not _macos_backup_exclusion_persisted(path):
            raise OSError('private data root backup exclusion was not persisted')
    finally:
        if value.value:
            core.CFRelease(value)
        if url:
            core.CFRelease(url)


def ensure_private_data_root(path: Path) -> None:
    """Prepare a local private root before sidecar stores any meeting data."""
    import os
    import stat
    path = Path(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0)
                         | getattr(os, 'O_NOFOLLOW', 0))
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISDIR(info.st_mode):
            raise OSError('private data root is not a directory')
        if os.name == 'posix':
            if info.st_uid != os.geteuid():
                raise OSError('private data root is not owned by this account')
            os.fchmod(descriptor, 0o700)
        marker = os.open('.metadata_never_index', os.O_WRONLY | os.O_CREAT
                         | getattr(os, 'O_NOFOLLOW', 0), 0o600, dir_fd=descriptor)
        os.close(marker)
        if sys.platform == 'darwin':
            _exclude_from_macos_backup(path)
    finally:
        os.close(descriptor)


def durable_sync(descriptor: int) -> None:
    """Request the native file barrier; failure never becomes an ACK.

    The caller owns ordering, EINTR retries and the durability profile. This
    primitive does not grant Windows/Linux the macOS capture receipt contract.
    """
    if sys.platform == "darwin":
        import fcntl
        fcntl.fcntl(descriptor, fcntl.F_FULLFSYNC)
    elif sys.platform == "win32":
        import msvcrt
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        flush = kernel.FlushFileBuffers
        flush.argtypes = [ctypes.c_void_p]
        flush.restype = ctypes.c_int
        if not flush(msvcrt.get_osfhandle(descriptor)):
            raise ctypes.WinError(ctypes.get_last_error())
    elif sys.platform.startswith("linux"):
        import os
        os.fdatasync(descriptor)
    else:
        raise OSError("native durable file barrier is unavailable")
