"""Existing ordinary session journal custody on local NTFS."""
import contextlib
import ctypes
import json
import os
import time
from pathlib import Path

from windows_capture_storage import (
    HeldFile, SessionRoot, StorageError, _IoStatus, _Native, _ObjectAttributes,
    _UnicodeString, _canonical_path, _leaf, w,
)

ORDINARY_STATE_JOURNAL = "ordinary-state.frames"


class _JournalNative(_Native):
    def open_existing(self, parent, name, *, writable=False):
        encoded = _leaf(name).encode("utf-16-le")
        if len(encoded) > 510:
            raise ValueError("journal component exceeds NTFS name bound")
        buffer = ctypes.create_unicode_buffer(name)
        string = _UnicodeString(len(encoded), len(encoded) + 2, ctypes.cast(buffer, w.LPWSTR))
        attributes = _ObjectAttributes(ctypes.sizeof(_ObjectAttributes), parent,
                                      ctypes.pointer(string), 0x40, None, None)
        handle, io = w.HANDLE(), _IoStatus()
        access = 0x80120000 | (0x40000000 if writable else 0)
        status = int(self.create_native(
            ctypes.byref(handle), access, ctypes.byref(attributes), ctypes.byref(io),
            None, 0, 1, 1, 0x00200060, None, 0,
        ))
        if status != 0 or io.status or io.information != 1 or not handle.value:
            if handle.value:
                self.close(handle.value)
            if status == -1073741772:
                raise FileNotFoundError(name)
            raise StorageError(f"existing journal custody refused: NTSTATUS={status}")
        return handle.value


class ExistingSessionRoot(SessionRoot):
    @classmethod
    def reopen(cls, path):
        parts = _canonical_path(path)
        native = _JournalNative()
        root = cls(native, path)
        try:
            if native.k.GetDriveTypeW(parts[0]) != 3:
                raise StorageError("only fixed local NTFS journals are eligible")
            drive = native.open_ancestor(parts[0])
            try:
                drive_state = native.state(drive, True)
            except BaseException:
                native.close(drive)
                raise
            root.ancestors.append((drive, drive_state))
            filesystem = ctypes.create_unicode_buffer(32)
            native.checked(native.k.GetVolumeInformationByHandleW, drive, None, 0,
                           None, None, None, filesystem, len(filesystem))
            if filesystem.value != "NTFS":
                raise StorageError("non-NTFS journal storage refused")
            for component in parts[1:-1]:
                handle = native.open_child(root.ancestors[-1][0], component, directory=True)
                try:
                    value = native.state(handle, True)
                    if value.volume != root.ancestors[0][1].volume:
                        raise StorageError("journal ancestor crossed retained volume")
                except BaseException:
                    native.close(handle)
                    raise
                root.ancestors.append((handle, value))
            root.handle = native.open_child(root.ancestors[-1][0], parts[-1], directory=True)
            root.initial = native.state(root.handle, True)
            if root.initial.volume != root.ancestors[0][1].volume:
                raise StorageError("journal root crossed retained volume")
            root.validate()
            return root
        except BaseException as primary:
            try:
                root.close()
            except BaseException as cleanup:
                primary.add_note(f"journal custody cleanup also failed: {cleanup!r}")
            raise

    def open_journal(self, name, *, writable=True):
        self.validate()
        handle = self.native.open_existing(self.handle, name, writable=writable)
        try:
            leaf = HeldFile(self, name, handle, False)
            if leaf.initial.volume != self.initial.volume:
                raise StorageError("journal file crossed retained volume")
        except BaseException:
            self.native.close(handle)
            raise
        self.files.append(leaf)
        return leaf


def directory_path(descriptor):
    """Current path of an open directory handle, which its sharing mode pins."""
    import msvcrt

    get = ctypes.WinDLL("kernel32", use_last_error=True).GetFinalPathNameByHandleW
    get.argtypes, get.restype = [w.HANDLE, w.LPWSTR, w.DWORD, w.DWORD], w.DWORD
    buffer = ctypes.create_unicode_buffer(32768)
    length = get(msvcrt.get_osfhandle(descriptor), buffer, len(buffer), 0)
    if not 0 < length < len(buffer):
        raise ctypes.WinError(ctypes.get_last_error())
    return buffer.value.removeprefix("\\\\?\\")


def protect_directory(path):
    """``chmod 0o700`` for Windows: owner-only protected DACL on our own directory.

    Only the DACL is written. A directory owned by someone else still fails the
    ``private`` check afterwards, as does a reparse point here.
    """
    native = _Native()
    set_security = native.a.SetKernelObjectSecurity
    set_security.argtypes, set_security.restype = [w.HANDLE, w.DWORD, ctypes.c_void_p], w.BOOL
    # READ_CONTROL | WRITE_DAC | list; BACKUP_SEMANTICS | OPEN_REPARSE_POINT
    handle = native.k.CreateFileW(str(path), 0x1 | 0x80 | 0x20000 | 0x40000, 3, None, 3,
                                  0x02200000, None)
    if handle == w.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        native.state(handle, True)
        with native.creation_security() as security:
            # DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION
            native.checked(set_security, handle, 0x80000004, security.descriptor)
        native.private(handle)
    finally:
        native.close(handle)


def open_renamable(path):
    """``os.open(..., O_RDWR | O_CREAT | O_EXCL)`` whose file may be renamed while open.

    POSIX allows that; Windows only with delete sharing, which ``os.open`` omits.
    """
    import msvcrt

    native = _Native()
    with native.creation_security() as security:
        handle = native.k.CreateFileW(str(path), 0xC0000000, 7, security, 1, 0x80, None)
        error = ctypes.get_last_error()  # releasing ``security`` overwrites it
    if handle == w.HANDLE(-1).value:
        raise ctypes.WinError(error)
    descriptor = msvcrt.open_osfhandle(handle, 0)
    msvcrt.setmode(descriptor, os.O_BINARY)
    return descriptor


def require_private(descriptor):
    """The DACL half of ``st_mode & 0o077``: raises unless owner-only."""
    import msvcrt

    _Native().private(msvcrt.get_osfhandle(descriptor))


def create_private_file(path, *, fresh=False):
    """Create an empty owner-only file; an existing one is kept unless ``fresh``.

    Returns whether this call created it.

    Truncating and renaming keep a file's security, so creating it here first is
    enough for a writer that then opens it with ``"w"`` and renames it.
    """
    native = _Native()
    if fresh:  # a stale temporary would carry its inherited ACL into the rename
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
    with native.creation_security() as security:
        handle = native.k.CreateFileW(str(path), 0x40000000, 1, security, 1, 0x80, None)
        error = ctypes.get_last_error()  # releasing ``security`` overwrites it
    if handle != w.HANDLE(-1).value:
        native.close(handle)
        return True
    if error != 80:  # ERROR_FILE_EXISTS
        raise ctypes.WinError(error)
    return False


def replace_file(source, destination):
    """Atomic same-directory replacement, flushed before returning (NTFS)."""
    native = _Native()
    for attempt in range(20):
        if native.k.MoveFileExW(str(source), str(destination), 0x1 | 0x8):
            return
        error = ctypes.get_last_error()
        # A reader without delete sharing (a scanner, our own journal append)
        # holds the old file for a moment: wait up to a second, then refuse.
        if error not in (5, 32) or attempt == 19:
            raise ctypes.WinError(error)
        time.sleep(0.05)


def _distinct_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise StorageError("duplicate session state field")
        result[name] = value
    return result


def _identified_row(line):
    """A JSON row with an id, without its clip path (a replay has none)."""
    try:
        row = json.loads(line)
    except ValueError:
        return None
    if type(row) is not dict or row.get("id") is None:
        return None
    row.pop("audio_filepath", None)
    return row


def _already_saved(content, payload):
    """True when the newest row with this id has this content.

    Text rows carry no id, so for them only an identical block counts.
    """
    row = _identified_row(payload)
    if row is None:
        # A rewritten transcript may end its lines with \r\n.
        content, payload = (part.replace(b"\r\n", b"\n") for part in (content, payload))
        return b"\n" + payload in b"\n" + content
    for line in reversed(content.splitlines()):
        saved = _identified_row(line)
        if saved is not None and saved["id"] == row["id"]:
            return saved == row
    return False


def append_existing_journal(path, payload, maximum_bytes, *, once=False):
    """Append one row while native sharing denies competing writes and deletes.

    ``once`` skips a row already committed, so a replay cannot duplicate it.
    Returns whether the row was written.
    """
    path = Path(path)
    root = ExistingSessionRoot.reopen(str(path.parent))
    try:
        state = root.open_journal("session.json", writable=False)
        state_size = state.initial.size
        if not 0 < state_size <= 1024**2:
            raise StorageError("ordinary session state size refused")
        declaration = json.loads(state.readback(0, state_size), object_pairs_hook=_distinct_fields)
        if (type(declaration) is not dict or type(declaration.get("schema_version")) is not int
                or declaration["schema_version"] != 2
                or declaration.get("session_id") != path.parent.name
                or declaration.get("capture_authority_backend") != "sqlite_hwm_v1"
                or "capture_output_budget_policy" in declaration):
            raise StorageError("ordinary session state authority refused")
        # The legacy manifest cannot authorize writes once framed state is
        # present. A migration must hold the same custody through publication.
        for marker in ("capture-sparse-v3.session", ".session-output-budget.lock",
                       ORDINARY_STATE_JOURNAL):
            try:
                signal = root.native.open_existing(root.handle, marker)
            except FileNotFoundError:
                continue
            root.native.close(signal)
            if marker == ORDINARY_STATE_JOURNAL:
                raise StorageError("ordinary state frames require a shared journal transaction")
            raise StorageError("candidate marker in ordinary session")
        try:
            leaf = root.open_journal(path.name)
        except FileNotFoundError:  # POSIX appends with O_CREAT
            create_private_file(path)
            leaf = root.open_journal(path.name)
        current = leaf.state()
        if not 0 < len(payload) <= 4 * 1024**2 or current.size > maximum_bytes:
            raise StorageError("ordinary journal size refused")
        # An incomplete tail was never committed. Repair it under the same
        # exclusive writable handle that admits the next row.
        end = current.size
        if end and leaf.readback(end - 1, 1) != b"\n":
            while end:
                start = max(0, end - 65536)
                boundary = leaf.readback(start, end - start).rfind(b"\n")
                if boundary >= 0:
                    end = start + boundary + 1
                    break
                end = start
            current = leaf.truncate(current, end)
            leaf.flush()
        # shortcut: reads the whole journal per row; index it if meetings grow past a few MB.
        if once and _already_saved(leaf.readback(0, end), payload):
            root.close()  # this path skips the ``else`` below
            return False
        if end + len(payload) > maximum_bytes:
            raise StorageError("ordinary journal size refused")
        try:
            appended = leaf.append(current, payload)
            flushed = leaf.flush()
            if (flushed != appended or appended.size != end + len(payload)
                    or leaf.readback(end, len(payload)) != payload):
                raise StorageError("ordinary journal readback differs")
        except BaseException as primary:
            try:
                observed = leaf.state()
                if observed.size != end:
                    leaf.truncate(observed, end)
                    leaf.flush()
            except BaseException as cleanup:
                primary.add_note(f"ordinary journal rollback also failed: {cleanup!r}")
            raise
    except BaseException as primary:
        try:
            root.close()
        except BaseException as cleanup:
            primary.add_note(f"journal custody cleanup also failed: {cleanup!r}")
        raise
    else:
        root.close()
    return True
