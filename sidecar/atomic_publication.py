"""Descriptor-relative private publication into a verified local directory."""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
import secrets
import stat


def _is_posix():
    return os.name == 'posix'


class PublicationDirectory:
    def __new__(cls, *args, **kwargs):
        # Off POSIX, hand over to the Windows adapter (sidecar/windows_publication.py)
        # when it exists; otherwise fall through to the refusal in __enter__.
        if cls is PublicationDirectory and not _is_posix():
            try:
                import windows_publication
                adapter = windows_publication.PublicationDirectory
            except (ImportError, AttributeError):
                adapter = None
            if adapter is not None:
                return adapter(*args, **kwargs)
        return super().__new__(cls)

    def __init__(self, path):
        self.requested = Path(path).absolute()
        # Explicit legacy local aliases select their canonical directory once.
        self.canonical = self.requested.resolve()
        self.descriptor = -1
        self._staged = {}

    def __enter__(self):
        if not _is_posix():
            raise OSError('descriptor-relative publication is unavailable')
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        descriptor = os.open(self.canonical.anchor, flags)
        try:
            for part in self.canonical.parts[1:]:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=descriptor)
                except FileExistsError:
                    pass
                child = os.open(part, flags, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = child
            self.descriptor = descriptor
            self.identity = self._identity(os.fstat(descriptor))
            self.fence()
            return self
        except BaseException:
            os.close(descriptor)
            self.descriptor = -1
            raise

    def __exit__(self, *_error):
        os.close(self.descriptor)
        self.descriptor = -1

    @staticmethod
    def _identity(info):
        return info.st_dev, info.st_ino

    def fence(self):
        if (self.requested.resolve() != self.canonical
                or self._identity(os.stat(self.canonical, follow_symlinks=False)) != self.identity
                or self._identity(os.fstat(self.descriptor)) != self.identity):
            raise OSError('publication directory identity changed')

    @staticmethod
    def _leaf(name):
        if not name or name in ('.', '..') or Path(name).name != name:
            raise ValueError('publication requires one filename')
        return name

    def authorize(self, session_dir, path, kind):
        import external_artifacts

        name = self._leaf(Path(path).name)
        return external_artifacts.authorize(
            session_dir, path, kind,
            expected_destination=str(self.canonical / name))

    def _regular(self, name, *, missing=False):
        try:
            info = os.stat(self._leaf(name), dir_fd=self.descriptor, follow_symlinks=False)
        except FileNotFoundError:
            if missing:
                return
            raise
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError('publication member is not a singly linked regular file')
        return self._identity(info)

    def remove(self, name):
        identity = self._staged.pop(name, None)
        if identity is None:
            return
        # Cleanup can safely use the held directory even after the lexical
        # export name changes. Only remove the file this instance created.
        with contextlib.suppress(FileNotFoundError):
            if self._regular(name) == identity:
                os.unlink(name, dir_fd=self.descriptor)

    def promote(self, source, destination, *, exclusive=False):
        self.fence()
        identity = self._regular(source)
        if self._staged.get(source) != identity:
            raise OSError('publication source identity changed')
        self._regular(destination, missing=True)
        if exclusive:
            os.link(source, destination, src_dir_fd=self.descriptor,
                    dst_dir_fd=self.descriptor, follow_symlinks=False)
            os.unlink(source, dir_fd=self.descriptor)
        else:
            os.replace(source, destination, src_dir_fd=self.descriptor,
                       dst_dir_fd=self.descriptor)
        self._staged.pop(source)
        self._staged[destination] = identity
        os.fsync(self.descriptor)
        self.fence()

    def write_reserved(self, name, render):
        """Render into a caller-registered private reservation without reopening it."""
        self.fence()
        descriptor = os.open(self._leaf(name), os.O_WRONLY | os.O_CREAT | os.O_EXCL
                             | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600,
                             dir_fd=self.descriptor)
        with os.fdopen(descriptor, 'wb') as output:
            self._staged[name] = self._identity(os.fstat(output.fileno()))
            render(output)
            output.flush()
            os.fsync(output.fileno())
        self.fence()

    def write(self, name, render, *, exclusive=False):
        self.fence()
        self._leaf(name)
        temporary = '.malbit-' + secrets.token_hex(16) + '.tmp'
        try:
            self.write_reserved(temporary, render)
            self.promote(temporary, name, exclusive=exclusive)
        finally:
            self.remove(temporary)


def write_atomic(path, render, *, exclusive=False):
    path = Path(path).absolute()
    with PublicationDirectory(path.parent) as directory:
        directory.write(path.name, render, exclusive=exclusive)
