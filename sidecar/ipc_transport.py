"""Owner-only Unix IPC checks shared by local transport adapters.

These complement endpoint-specific authentication (such as exact parent PID),
which callers must retain. Windows pipes require a separate native adapter.
"""
import os
import stat

from platform_os import unix_peer_uid


def require_current_user_peer(stream):
    if unix_peer_uid(stream) != os.geteuid():
        raise PermissionError("local IPC peer is not the current account")


def private_socket_identity(path):
    parent = os.lstat(os.path.dirname(os.path.abspath(path)))
    if (not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.geteuid()
            or stat.S_IMODE(parent.st_mode) != 0o700):
        raise PermissionError("local IPC requires a private owner-only 0700 directory")
    info = os.lstat(path)
    if (not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o600):
        raise PermissionError("local IPC requires a private owner-only 0600 socket")
    return info.st_dev, info.st_ino
