"""Borrowed unbuffered seekable output with admission held across each mutation.

Does not open, publish, fsync or delete files. The caller owns those authority
boundaries. Admission receives (projected_size, growth_bytes) and must return a
context manager holding its shared quota/identity fence through the actual I/O.
The borrowed descriptor must not be concurrently used or reconfigured; fences
detect changes at admission boundaries, not arbitrary concurrent kernel I/O.
"""
import io
import fcntl
import os
import stat


class BinaryOutputRefused(RuntimeError):
    pass


class BoundedBinaryOutput:
    def __init__(self, output, maximum_bytes, admit):
        if not isinstance(output, io.FileIO) or not output.writable() or not output.seekable():
            raise ValueError("owned unbuffered seekable FileIO required")
        if fcntl.fcntl(output.fileno(), fcntl.F_GETFL) & os.O_APPEND:
            raise ValueError("append mode cannot honor seekable output accounting")
        if type(maximum_bytes) is not int or maximum_bytes < 0 or not callable(admit):
            raise ValueError("finite ceiling and admission callback required")
        value = os.fstat(output.fileno())
        if not stat.S_ISREG(value.st_mode) or value.st_nlink != 1 or value.st_size > maximum_bytes:
            raise ValueError("private regular bounded output required")
        self.output = output
        self.maximum_bytes = maximum_bytes
        self.admit = admit
        self.identity = value.st_dev, value.st_ino
        self.highwater = value.st_size
        self.failed = False
        self.closed = False

    def _state(self):
        if self.closed or self.failed:
            raise BinaryOutputRefused("binary output closed or uncertain")
        if fcntl.fcntl(self.output.fileno(), fcntl.F_GETFL) & os.O_APPEND:
            self.failed = True
            raise BinaryOutputRefused("binary output descriptor flags changed")
        value = os.fstat(self.output.fileno())
        if ((value.st_dev, value.st_ino) != self.identity or value.st_nlink != 1
                or value.st_size != self.highwater):
            self.failed = True
            raise BinaryOutputRefused("binary output identity or size changed")
        return value

    def write(self, payload):
        self._state()
        view = memoryview(payload).cast("B")
        position = self.output.tell()
        projected = max(self.highwater, position + len(view))
        if projected > self.maximum_bytes:
            raise BinaryOutputRefused("binary output ceiling")
        growth = projected - self.highwater
        attempted = False
        completed = False
        try:
            with self.admit(projected, growth):
                self._state()
                if self.output.tell() != position:
                    self.failed = True
                    raise BinaryOutputRefused("binary output position changed during admission")
                # Include admission exit in the uncertainty boundary, not only
                # the actual I/O; an exit failure cannot authorize reuse.
                attempted = True
                written = self.output.write(view)
                if type(written) is not int or written != len(view):
                    raise BinaryOutputRefused("binary output partial write")
                value = os.fstat(self.output.fileno())
                if ((value.st_dev, value.st_ino) != self.identity
                        or value.st_size != projected):
                    raise BinaryOutputRefused("binary output post-write fence")
                self.highwater = projected
                completed = True
        except BaseException:
            if attempted:
                self.failed = True
            raise
        finally:
            if attempted and not completed:
                self.failed = True
        self._state()  # Admission must not suppress an uncertain I/O failure.
        return written

    def tell(self):
        self._state()
        return self.output.tell()

    def seek(self, offset, whence=os.SEEK_SET):
        self._state()
        if type(offset) is not int or type(whence) is not int or whence not in (0, 1, 2):
            raise ValueError("integer seek required")
        target = offset + (0 if whence == 0 else self.output.tell() if whence == 1 else self.highwater)
        if not 0 <= target <= self.maximum_bytes:
            raise BinaryOutputRefused("binary output seek bound")
        return self.output.seek(target)

    def truncate(self, size=None):
        self._state()
        target = self.output.tell() if size is None else size
        if type(target) is not int or not 0 <= target <= self.maximum_bytes:
            raise BinaryOutputRefused("binary output truncate bound")
        attempted = False
        completed = False
        try:
            with self.admit(target, max(0, target - self.highwater)):
                self._state()
                attempted = True
                result = self.output.truncate(target)
                value = os.fstat(self.output.fileno())
                if value.st_size != target or (value.st_dev, value.st_ino) != self.identity:
                    raise BinaryOutputRefused("binary output truncate fence")
                self.highwater = target
                completed = True
        except BaseException:
            if attempted:
                self.failed = True
            raise
        finally:
            if attempted and not completed:
                self.failed = True
        self._state()
        return result

    def flush(self):
        self._state()
        return self.output.flush()

    def fileno(self):
        self._state()
        return self.output.fileno()

    def seekable(self):
        return not self.closed and not self.failed

    def writable(self):
        return not self.closed and not self.failed

    def close(self):
        # Borrowed handle is always the caller's responsibility.
        self.closed = True
