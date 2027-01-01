"""Versioned PCM-bearing redo journal for grouped capture durability."""

from __future__ import annotations
import base64
import concurrent.futures
import contextlib
import dataclasses
import queue
import threading
import time
import hashlib
import json
import os
import sqlite3
import stat
import struct

from platform_os import durable_sync

if os.name == "nt":  # held-handle equivalents; POSIX keeps the real module
    import windows_capture_os as os

NAME = "capture-pcm-journal.v1"
_MAX_RECORD = 8 * 1024 * 1024


def _write(fd, data):
    while data:
        count = os.write(fd, data)
        if count <= 0:
            raise OSError("PCM journal short write")
        data = data[count:]


class PcmJournal:
    def __init__(self, directory_fd, session_id, recorder_incarnation):
        self.directory_fd = directory_fd
        self.session_id = session_id
        self.recorder_incarnation = recorder_incarnation
        self.sync_count = 0
        self.pending = queue.Queue(maxsize=4096)
        self.error = None
        self.lock = threading.Lock()
        self.closed = False
        self.thread = threading.Thread(target=self._run, name="capture-pcm-journal", daemon=False)
        self.thread.start()

    def submit(self, intent):
        future = concurrent.futures.Future()
        with self.lock:
            if self.error is not None or self.closed:
                future.set_exception(self.error or OSError("PCM journal is closed"))
            else:
                self.pending.put_nowait((intent, future))
        return future

    def _run(self):
        waiters = []
        self.fd = -1
        try:
            flags = os.O_WRONLY | os.O_APPEND | os.O_CLOEXEC | os.O_NOFOLLOW
            # Creation belongs to the current live coordinator only. Recovered
            # journals are replay-only; no append can follow a torn tail.
            self.fd = os.open(NAME, flags | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=self.directory_fd)
            os.fsync(self.directory_fd)
            info = os.fstat(self.fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o077:
                raise OSError("PCM journal ownership is unavailable")
            deadline = time.monotonic() + 0.5
            while True:
                try:
                    entry = self.pending.get(timeout=max(0, deadline - time.monotonic()))
                except queue.Empty:
                    entry = "deadline"
                if entry is None:
                    self._sync(waiters)
                    return
                if entry != "deadline":
                    intent, future = entry
                    waiters.append(future)
                    record = {
                        "v": 1,
                        "session_id": intent.session_id,
                        "recorder_incarnation": intent.recorder_incarnation,
                        "source": intent.source,
                        "stream_epoch": intent.stream_epoch,
                        "lease_incarnation": intent.lease_incarnation,
                        "sequence": intent.sequence,
                        "start": intent.canonical_sample_start,
                        "end": intent.canonical_sample_end,
                        "pcm": base64.b64encode(intent.canonical_pcm).decode("ascii"),
                        "intent": {
                            key: value
                            for key, value in dataclasses.asdict(intent).items()
                            if key != "canonical_pcm"
                        },
                    }
                    raw = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
                    if len(raw) > _MAX_RECORD:
                        raise OSError("PCM journal record exceeds its bound")
                    _write(
                        self.fd, struct.pack("<I", len(raw)) + raw + hashlib.sha256(raw).digest()
                    )
                if time.monotonic() >= deadline:
                    self._sync(waiters)
                    waiters = []
                    deadline = time.monotonic() + 0.5
        except BaseException as error:
            with self.lock:
                self.error = error
                failed = list(waiters)
                while True:
                    try:
                        entry = self.pending.get_nowait()
                    except queue.Empty:
                        break
                    if isinstance(entry, tuple):
                        failed.append(entry[1])
            for future in failed:
                if not future.done():
                    future.set_exception(error)

        finally:
            if self.fd >= 0:
                os.close(self.fd)

    def _sync(self, waiters):
        if waiters:
            durable_sync(self.fd)
            self.sync_count += 1
            for future in waiters:
                future.set_result(True)

    def close(self):
        with self.lock:
            self.closed = True
            if self.thread.is_alive() and self.error is None:
                self.pending.put_nowait(None)
        self.thread.join()
        if self.error is not None:
            raise self.error


def recover_prefixes(directory_fd, hwm_path, session_id, recorder_incarnation):
    """Repair only a missing suffix authenticated by the selected SQLite HWM.

    Legacy sessions without this journal retain the existing recovery path.
    Existing contradictory PCM bytes are never overwritten.
    """
    try:
        journal = os.open(NAME, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=directory_fd)
    except FileNotFoundError:
        return
    candidates = {}
    try:
        info = os.fstat(journal)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError("PCM journal recovery owner is unavailable")
        from capture_hwm import CaptureHWMSnapshot

        with contextlib.closing(
            sqlite3.connect(hwm_path.as_uri() + "?mode=ro", uri=True)
        ) as database:
            row = database.execute(
                "SELECT payload,payload_sha256 FROM capture_hwm_snapshot WHERE singleton=1"
            ).fetchone()
        if row is None or hashlib.sha256(row[0]).hexdigest() != row[1]:
            raise OSError("PCM journal recovery HWM digest is invalid")
        snapshot = CaptureHWMSnapshot.from_canonical_bytes(row[0])
        if (
            snapshot.session_id != session_id
            or snapshot.recorder_incarnation != recorder_incarnation
        ):
            raise OSError("PCM journal recovery identity is invalid")
        for lane in (snapshot.mic, snapshot.system):
            if lane.present and lane.canonical_byte_end:
                try:
                    existing = os.open(
                        f"{lane.source}.pcm", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd
                    )
                except FileNotFoundError:
                    existing = -1
                if existing >= 0:
                    try:
                        info = os.fstat(existing)
                        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                            raise OSError("existing PCM owner is unavailable")
                        if info.st_size >= lane.canonical_byte_end:
                            digest = hashlib.sha256()
                            position = 0
                            while position < lane.canonical_byte_end:
                                block = os.pread(
                                    existing,
                                    min(1 << 20, lane.canonical_byte_end - position),
                                    position,
                                )
                                if not block:
                                    raise OSError("existing PCM prefix changed")
                                digest.update(block)
                                position += len(block)
                            if digest.hexdigest() != lane.canonical_prefix_sha256:
                                raise OSError("existing PCM disagrees with HWM; archive preserved")
                            continue
                    finally:
                        os.close(existing)
                name = f".{lane.source}.journal-recovery"
                descriptor = os.open(
                    name,
                    os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=directory_fd,
                )
                candidates[lane.source] = (lane, name, descriptor)
        with os.fdopen(journal, "rb") as source:
            journal = -1
            while header := source.read(4):
                if len(header) != 4:
                    break
                size = struct.unpack("<I", header)[0]
                if not 0 < size <= _MAX_RECORD:
                    raise OSError("PCM journal record length is invalid")
                raw, digest = source.read(size), source.read(32)
                if len(raw) != size or len(digest) != 32:
                    break
                if hashlib.sha256(raw).digest() != digest:
                    raise OSError("PCM journal checksum is invalid")
                record = json.loads(raw)
                if (
                    record.get("v") != 1
                    or record.get("session_id") != session_id
                    or record.get("recorder_incarnation") != recorder_incarnation
                ):
                    raise OSError("PCM journal record identity is invalid")
                if record["source"] not in candidates:
                    continue
                lane, _name, descriptor = candidates[record["source"]]
                start, end = record["start"] * 2, record["end"] * 2
                if start >= lane.canonical_byte_end:
                    continue
                pcm = base64.b64decode(record["pcm"], validate=True)
                if len(pcm) != end - start or end > lane.canonical_byte_end:
                    raise OSError("PCM journal range is invalid")
                present = os.lseek(descriptor, 0, os.SEEK_END)
                if start < present:
                    if os.pread(descriptor, len(pcm), start) != pcm:
                        raise OSError("PCM journal has conflicting replay branches")
                    continue
                if start != present:
                    raise OSError("PCM journal prefix is incomplete")
                _write(descriptor, pcm)
        for lane, _name, candidate in candidates.values():
            if os.fstat(candidate).st_size != lane.canonical_byte_end:
                raise OSError("PCM journal does not cover selected HWM")
            digest = hashlib.sha256()
            position = 0
            while block := os.pread(candidate, 1 << 20, position):
                digest.update(block)
                position += len(block)
            if digest.hexdigest() != lane.canonical_prefix_sha256:
                raise OSError("PCM journal prefix does not match selected HWM")
            target = os.open(
                f"{lane.source}.pcm",
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                0o600,
                dir_fd=directory_fd,
            )
            try:
                info = os.fstat(target)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise OSError("PCM journal target ownership is unavailable")
                position = 0
                while position < min(info.st_size, lane.canonical_byte_end):
                    size = min(1 << 20, info.st_size - position, lane.canonical_byte_end - position)
                    if os.pread(target, size, position) != os.pread(candidate, size, position):
                        raise OSError("existing PCM disagrees with journal; archive preserved")
                    position += size
                if info.st_size < lane.canonical_byte_end:
                    os.lseek(target, info.st_size, os.SEEK_SET)
                    position = info.st_size
                    while block := os.pread(candidate, 1 << 20, position):
                        _write(target, block)
                        position += len(block)
                    durable_sync(target)
            finally:
                os.close(target)
        os.fsync(directory_fd)
    finally:
        if journal >= 0:
            os.close(journal)
        for _lane, name, descriptor in candidates.values():
            os.close(descriptor)
            os.unlink(name, dir_fd=directory_fd)


def pending_intents(directory_fd, session_id, recorder_incarnation):
    """Stream complete journal intents; the existing HWM CAS decides replay."""
    from capture_durability import CaptureFrameIntent
    from capture_hwm import CaptureAlignment

    try:
        descriptor = os.open(NAME, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
    except FileNotFoundError:
        return
    with os.fdopen(descriptor, "rb") as source:
        while header := source.read(4):
            if len(header) != 4:
                return
            size = struct.unpack("<I", header)[0]
            if not 0 < size <= _MAX_RECORD:
                raise OSError("PCM journal replay record is invalid")
            raw, digest = source.read(size), source.read(32)
            if len(raw) != size or len(digest) != 32:
                return
            if hashlib.sha256(raw).digest() != digest:
                raise OSError("PCM journal replay checksum is invalid")
            record = json.loads(raw)
            if (
                record["session_id"] != session_id
                or record["recorder_incarnation"] != recorder_incarnation
            ):
                raise OSError("PCM journal replay identity is invalid")
            fields = record["intent"]
            fields["canonical_pcm"] = base64.b64decode(record["pcm"], validate=True)
            if fields.get("alignment") is not None:
                fields["alignment"] = CaptureAlignment(**fields["alignment"])
            yield CaptureFrameIntent(**fields)
