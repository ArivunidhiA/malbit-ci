"""Read-only native Windows glossary capture, not durable publication.

The complete call holds non-reparse ancestors and input files. Native sharing
and final observations are custody checks, not perpetual filesystem isolation.
Only named-open errors 2/3 establish absence. No script/runtime/model imports.
"""
import hashlib
import os
import time
from pathlib import PureWindowsPath


class WindowsGlossaryError(RuntimeError):
    pass


class _Absent(Exception):
    """A specific native named-open operation observed error 2 or 3."""


class NativeAPI:
    def __init__(self):
        import ctypes
        self.ctypes = ctypes
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        handle, word = ctypes.c_void_p, ctypes.c_uint32

        class Basic(ctypes.Structure):
            _fields_ = [(name, ctypes.c_int64) for name in
                        ('creation', 'access', 'write', 'change')] + [('attributes', word)]

        class Standard(ctypes.Structure):
            _fields_ = [('allocation', ctypes.c_int64), ('size', ctypes.c_int64),
                        ('nlink', word), ('delete_pending', ctypes.c_ubyte),
                        ('directory', ctypes.c_ubyte)]

        class FileId(ctypes.Structure):
            _fields_ = [('volume', ctypes.c_uint64), ('file_id', ctypes.c_ubyte * 16)]

        self.structures = ((0, Basic), (1, Standard), (18, FileId))
        self.invalid = handle(-1).value
        self.kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, word, word, handle, word, word, handle]
        self.kernel.CreateFileW.restype = handle
        self.kernel.GetFileInformationByHandleEx.argtypes = [handle, ctypes.c_int, handle, word]
        self.kernel.GetFileInformationByHandleEx.restype = ctypes.c_int
        self.kernel.GetFileType.argtypes = [handle]
        self.kernel.GetFileType.restype = word
        self.kernel.ReadFile.argtypes = [handle, handle, word, ctypes.POINTER(word), handle]
        self.kernel.ReadFile.restype = ctypes.c_int
        self.kernel.CloseHandle.argtypes = [handle]
        self.kernel.CloseHandle.restype = ctypes.c_int

    def error(self, *, named_open=False):
        code = self.ctypes.get_last_error()
        if named_open and code in (2, 3):
            raise _Absent()
        raise OSError(code, 'native glossary handle operation refused')

    def open(self, path, directory):
        # OPEN_REPARSE_POINT; BACKUP_SEMANTICS for directories. GENERIC_READ,
        # FILE_SHARE_READ only, OPEN_EXISTING, noninheritable security attributes.
        flags = 0x00200000 | (0x02000000 if directory else 0)
        for attempt in range(10):
            handle = self.kernel.CreateFileW(str(path), 0x80000000, 1, None, 3, flags, None)
            # 32 (sharing violation): another program briefly holds write or
            # delete access. Wait up to half a second, then refuse as before.
            if (handle not in (None, self.invalid) or attempt == 9
                    or self.ctypes.get_last_error() != 32):
                break
            time.sleep(0.05)
        if handle is None or handle == self.invalid:
            self.error(named_open=True)
        return handle

    def info(self, handle):
        values = []
        for kind, structure in self.structures:
            value = structure()
            if not self.kernel.GetFileInformationByHandleEx(
                handle, kind, self.ctypes.byref(value), self.ctypes.sizeof(value)
            ):
                self.error()
            values.append(value)
        basic, standard, identity = values
        return dict(volume=identity.volume, file_id=bytes(identity.file_id),
                    attributes=basic.attributes, directory=bool(standard.directory),
                    delete_pending=bool(standard.delete_pending), nlink=standard.nlink,
                    size=standard.size, creation=basic.creation, write=basic.write,
                    change=basic.change, file_type=self.kernel.GetFileType(handle))

    def read(self, handle, maximum):
        buffer = self.ctypes.create_string_buffer(maximum)
        count = self.ctypes.c_uint32()
        if not self.kernel.ReadFile(handle, buffer, maximum, self.ctypes.byref(count), None):
            self.error()
        return buffer.raw[:count.value]

    def close(self, handle):
        if not self.kernel.CloseHandle(handle):
            self.error()


def _path(value):
    path = PureWindowsPath(os.path.abspath(value))
    if (not path.is_absolute() or len(path.drive) != 2 or path.drive[1] != ':'
            or not path.drive[0].isascii() or not path.drive[0].isalpha()
            or len(path.parts) > 256):
        raise WindowsGlossaryError('ordinary absolute Windows glossary path required')
    reserved = {'CON', 'PRN', 'AUX', 'NUL', 'CLOCK$'}
    reserved |= {prefix + digit for prefix in ('COM', 'LPT') for digit in '123456789¹²³'}
    for part in path.parts[1:]:
        try:
            encoded = part.encode('utf-16-le', 'strict')
            part.encode('utf-8', 'strict')
        except UnicodeError as error:
            raise WindowsGlossaryError('glossary name encoding refused') from error
        if (not part or part in ('.', '..') or part[-1:] in ('.', ' ')
                or any(ord(char) < 32 or char in '<>:"/\\|?*' for char in part)
                or part.split('.', 1)[0].rstrip(' ').upper() in reserved or len(encoded) > 510):
            raise WindowsGlossaryError('unsafe Windows glossary name')
    return path


class _Capture:
    def __init__(self, api):
        self.api, self.nodes, self.absences = api, {}, set()
        self.payloads = {}
        self.holders = set()  # folders that hold glossary sources

    @staticmethod
    def check(info, directory):
        forbidden = 0x400 | 0x40 | 0x1000 | 0x40000 | 0x400000
        if (info['file_type'] != 1 or info['directory'] is not directory
                or bool(info['attributes'] & 0x10) is not directory
                or info['attributes'] & forbidden or info['delete_pending']
                or not info['volume'] or len(info['file_id']) != 16 or not any(info['file_id'])
                or info['size'] < 0 or (not directory and info['nlink'] != 1)):
            raise WindowsGlossaryError('unsafe native glossary input')

    def retain(self, path, directory):
        key = str(path).casefold()
        if key in self.nodes:
            node = self.nodes[key]
            if node[3] is not directory:
                raise WindowsGlossaryError('glossary input type conflict')
            return node
        handle = self.api.open(path, directory)
        try:
            info = self.api.info(handle)
            self.check(info, directory)
        except BaseException as primary:
            try:
                self.api.close(handle)
            except BaseException as cleanup:
                primary.add_note('glossary cleanup also failed: ' + type(cleanup).__name__)
            raise
        node = (path, handle, info, directory)
        self.nodes[key] = node
        return node

    def directory(self, path, *, optional=False):
        self.holders.add(path)
        for parent in (*reversed(path.parents), path):
            try:
                self.retain(parent, True)
            except _Absent:
                if not optional:
                    raise WindowsGlossaryError('required glossary source directory is missing') from None
                # Retained existing ancestors remain held. Reprobe this exact
                # first missing component, not an unchecked descendant path.
                self.absences.add((parent, True))
                return False
        return True

    def source(self, directory, name, required, maximum):
        path = directory / name
        try:
            node = self.retain(path, False)
        except _Absent:
            if required:
                raise WindowsGlossaryError('required effective glossary source is missing') from None
            self.absences.add((path, False))
            return None
        if node[2]['size'] > maximum:
            raise WindowsGlossaryError('glossary source exceeds byte bound')
        key = str(path).casefold()
        if key in self.payloads:
            # Different inventory roles can name this exact retained file.
            # ReadFile advanced its private cursor; reuse admitted bytes only
            # while native identity and timestamps still match their capture.
            if self.api.info(node[1]) != node[2]:
                raise WindowsGlossaryError('held glossary source changed')
            return self.payloads[key]
        chunks, count = [], 0
        while True:
            chunk = self.api.read(node[1], min(65536, maximum - count + 1))
            if not chunk:
                break
            count += len(chunk)
            if count > maximum:
                raise WindowsGlossaryError('glossary source exceeds byte bound')
            chunks.append(chunk)
        if count != node[2]['size']:
            raise WindowsGlossaryError('glossary source length changed')
        raw = b''.join(chunks)
        self.payloads[key] = raw
        return raw

    def validate(self):
        for path, handle, expected, directory in self.nodes.values():
            # Any program may add a file to a folder above the glossary (the
            # user profile, Temp), which moves its size and times. Its identity,
            # kind and attributes must still match.
            moving = (('size', 'write', 'change') if path not in self.holders
                      and any(path in holder.parents for holder in self.holders) else ())

            def view(info):
                return {key: value for key, value in info.items() if key not in moving}

            if view(self.api.info(handle)) != view(expected):
                raise WindowsGlossaryError('held glossary source changed')
            try:
                named = self.api.open(path, directory)
            except _Absent:
                raise WindowsGlossaryError('named glossary source disappeared') from None
            try:
                if view(self.api.info(named)) != view(expected):
                    raise WindowsGlossaryError('named glossary source changed')
            finally:
                self.api.close(named)
        for path, directory in self.absences:
            try:
                handle = self.api.open(path, directory)
            except _Absent:
                continue
            self.api.close(handle)
            raise WindowsGlossaryError('optional glossary source appeared')

    def close(self, primary):
        errors = []
        for _, handle, _, _ in reversed(tuple(self.nodes.values())):
            try:
                self.api.close(handle)
            except BaseException as error:
                errors.append(type(error).__name__)
        self.nodes.clear()
        self.payloads.clear()
        if errors:
            if primary is not None:
                primary.add_note('native glossary cleanup failures: ' + ','.join(errors))
            else:
                raise WindowsGlossaryError('native glossary handles could not be closed')


def read_optional_source(path, maximum):
    """Read one bounded source while holding non-reparse ancestors and leaf."""
    if os.name != 'nt':
        raise WindowsGlossaryError('native Windows glossary capture unavailable')
    source = _path(path)
    capture = _Capture(NativeAPI())
    primary = None
    try:
        raw = (capture.source(source.parent, source.name, False, maximum)
               if capture.directory(source.parent, optional=True) else None)
        capture.validate()
        return raw
    except BaseException as error:
        primary = error
        raise
    finally:
        capture.close(primary)


def capture_sources(base, override, policy_path, specs, maximum, allow_missing_required, *, api=None):
    if os.name != 'nt':
        raise WindowsGlossaryError('native Windows glossary capture unavailable')
    capture = _Capture(NativeAPI() if api is None else api)
    primary = None
    try:
        roots = {'base': _path(base), 'override': _path(override)}
        policy = _path(policy_path)
        present_roots = {'base': capture.directory(roots['base']),
                         'override': capture.directory(roots['override'], optional=True)}
        records, sources = [], {}
        for role, scope, filename, required in specs:
            raw = (capture.source(roots[scope], filename, required and not allow_missing_required, maximum)
                   if present_roots[scope] else None)
            sources[role] = raw
            records.append(dict(role=role, scope=scope, filename=filename,
                path=os.path.abspath(os.path.join(base if scope == 'base' else override, filename)),
                required=required, present=raw is not None, bytes=len(raw) if raw is not None else 0,
                sha256=hashlib.sha256(raw).hexdigest() if raw is not None else None))
        raw = (capture.source(policy.parent, policy.name, False, maximum)
               if capture.directory(policy.parent, optional=True) else None)
        sources['managed_trust_policy'] = raw
        records.append(dict(role='managed_trust_policy', scope='administrator', filename=policy.name,
            path=os.path.abspath(policy_path), required=False, present=raw is not None,
            bytes=len(raw) if raw is not None else 0,
            sha256=hashlib.sha256(raw).hexdigest() if raw is not None else None))
        capture.validate()
        return tuple(records), sources
    except BaseException as error:
        primary = error
        raise
    finally:
        capture.close(primary)
