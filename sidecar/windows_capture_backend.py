"""``capture_hwm.WindowsDurabilityBackend`` for local NTFS.

Nothing here registers itself. The sidecar must not call
``register_windows_durability_backend`` until every check in
docs/production-goal/WINDOWS_CAPTURE_DESIGN.md passes on Windows; until then
WINDOWS_WRITE_THROUGH stays unadmitted. No power-loss claim is made.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

from capture_hwm import WindowsDurabilityBackend
from windows_capture_storage import StorageError, _Native, _leaf, w


class WindowsNtfsBackend(WindowsDurabilityBackend):
    def __init__(self):
        self._native = _Native()

    def flush_file(self, descriptor: int) -> None:
        import msvcrt

        import windows_capture_os

        if descriptor >= windows_capture_os._DIRECTORY_BASE:
            return self.flush_directory(windows_capture_os.directory_path(descriptor))

        self._native.checked(self._native.k.FlushFileBuffers,
                             msvcrt.get_osfhandle(descriptor))

    def flush_directory(self, directory: str | os.PathLike[str]) -> None:
        """Flush ``directory`` while every component is held and not a reparse point."""
        path = Path(os.path.abspath(directory))
        if len(path.anchor) != 3:
            raise StorageError("a local drive directory is required")
        native, held = self._native, []
        try:
            current = Path(path.anchor)
            for part in (None, *path.parts[1:]):
                if part is not None:
                    current /= _leaf(part)
                access = 0x1 | 0x80 | 0x20000 | 0x100000  # list: share modes apply
                if current == path:
                    access |= 0x40000000  # GENERIC_WRITE, required to flush
                handle = native.k.CreateFileW(str(current), access, 3, None, 3,
                                              0x02200000, None)
                if handle == w.HANDLE(-1).value:
                    raise ctypes.WinError(ctypes.get_last_error())
                held.append(handle)
                native.state(handle, True)  # refuses reparse points and files
            native.checked(native.k.FlushFileBuffers, held[-1])
        finally:
            for handle in reversed(held):
                native.close(handle)
