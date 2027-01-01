"""D0.006 / D0.011 — canonical chunked PCM with sample offsets, and streaming
export.

`D0.006`'s acceptance is *"sample counts reconcile; authenticated recovery"*
and `D0.011`'s is *"fixed memory; MP3 optional"*. Both are about not losing a
meeting, from opposite ends: one is how the audio gets onto disk, the other is
how it comes back off without a 90-minute session becoming a 1 GB allocation.

## Layout

Audio is stored as a stream of `storage_codec` records. Each record's payload
is a fixed 12-byte chunk header followed by little-endian signed-16 samples:

```text
  start_sample  8  big-endian absolute sample offset from session start
  sample_count  4  samples in THIS chunk
  ---- 12 bytes ----
  samples       sample_count * 2 bytes, s16le
```

The offsets are stored **inside** the encrypted payload, not in the envelope,
so nothing about the recording's timing is readable without the key. That
would normally make building an index expensive, except for one property this
layer already guarantees: every codec here preserves record length. So a
reader can derive each chunk's sample count from the envelope's plaintext
`length` field alone — `(length - 12) // 2` — and build an exact random-access
index with **no decryption at all**. When a chunk is actually read, the
in-payload header is checked against the index; a mismatch means the file's
framing and its content disagree, which is corruption, and it raises.

That check is what "sample counts reconcile" means here, and it is why the
offsets are duplicated: an index derived from framing and an offset written by
the capture path are two independent statements about the same fact, so they
can be made to disagree loudly instead of silently drifting.

## Recovery

A torn tail (the process died mid-append) drops exactly the last incomplete
chunk and is REPORTED via `PcmReadResult.torn_bytes` — never silently. Every
chunk before it is MAC-verified, so recovery is authenticated: a recovered
recording is either byte-correct or refuses to pretend it is.

## Export (D0.011)

`stream_wav()` and `stream_mix_wav()` hold one block at a time. The
`wave` module patches the RIFF header on close, so nothing needs the total
length up front and memory is O(block), not O(session). MP3 is strictly
optional: `export_mp3()` returns None when ffmpeg is missing or fails, because
per the master plan's M2.010 "encoder failure cannot fail audio" — the
lossless WAV is the artifact that matters.
"""
from __future__ import annotations

import os
import struct
import subprocess
import wave
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

import storage_faults
import storage_v3
from storage_codec import (
    HEADER_STRUCT,
    HEADER_SIZE,
    MAGIC,
    TAG_SIZE,
    StorageCodec,
    StorageCodecError,
    decode_record,
    encode_record,
)
from storage_v3 import SessionStorageError, fsync_dir

SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2

CHUNK_HEADER = struct.Struct(">QI")
CHUNK_HEADER_SIZE = CHUNK_HEADER.size          # 12

# One second per chunk. Chosen as the same granularity `DurableSessionRecorder`
# already uses for its block reads: small enough that a crash costs at most a
# second of audio, large enough that an 8-hour session is ~29k records rather
# than millions.
DEFAULT_CHUNK_SAMPLES = SAMPLE_RATE

# Export block size. 64k samples is 128 KB per buffer — the "fixed memory"
# D0.011 asks for, independent of session length.
EXPORT_BLOCK_SAMPLES = 1 << 16

_P_PCM_APPEND = storage_faults.register_point("pcm.append", byte_point=True)
_P_PCM_FSYNC = storage_faults.register_point("pcm.fsync")
_P_PCM_CLOSE = storage_faults.register_point("pcm.close_fsync")
_P_WAV_WRITE = storage_faults.register_point("export.wav_write")
_P_WAV_COMMIT = storage_faults.register_point("export.wav_commit")


class PcmStorageError(SessionStorageError):
    """Chunked PCM could not be written or read."""


# --------------------------------------------------------------------------
# Writer.
# --------------------------------------------------------------------------

class ChunkedPCMWriter:
    """Append-only, authenticated, sample-offset-carrying PCM writer.

    One writer per channel per session. `add_samples()` buffers until a whole
    chunk is available so the record count stays predictable; `flush()` forces
    a short chunk out, which the Stop path uses so the last partial second is
    durable before the session is sealed.
    """

    def __init__(self, path: str, codec: StorageCodec, *,
                 chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
                 start_sample: int = 0):
        if chunk_samples <= 0:
            raise PcmStorageError("chunk_samples must be positive")
        self.path = os.path.abspath(path)
        self.codec = codec
        self.chunk_samples = int(chunk_samples)
        self._pending = bytearray()
        self._sequence = 0
        self._samples_written = int(start_sample)
        self._closed = False
        directory = os.path.dirname(self.path) or "."
        created = not os.path.exists(self.path)
        self._fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                           0o600)
        if created:
            fsync_dir(directory)
        else:
            # Reopening an existing stream: recover its true end so appended
            # chunks continue the sample timeline instead of restarting it.
            self._resume()

    def _resume(self) -> None:
        result = read_pcm_index(self.path, self.codec)
        if result.torn_bytes:
            # Heal before appending. Leaving a fragment in place would make
            # every subsequent chunk unreadable, turning a one-second loss
            # into a whole-session loss.
            with open(self.path, "r+b") as handle:
                handle.truncate(result.good_bytes)
                handle.flush()
                os.fsync(handle.fileno())
        self._sequence = len(result.chunks)
        self._samples_written = result.total_samples

    @property
    def samples_written(self) -> int:
        """Samples DURABLY on disk. Deliberately excludes the pending buffer:
        a caller reconciling sample counts must never be told about audio that
        a crash would take with it."""
        return self._samples_written

    @property
    def pending_samples(self) -> int:
        return len(self._pending) // SAMPLE_WIDTH

    def add_samples(self, samples) -> int:
        """Accept s16le bytes, a `CanonicalPCM16`, or a float32 ndarray.

        Returns the number of samples accepted. Float input is converted with
        the same `clip * 32767` the v2 recorder uses, so the two formats stay
        bit-comparable during any migration.
        """
        if self._closed:
            raise PcmStorageError("write to a closed PCM stream")
        raw = _as_s16le(samples)
        if not raw:
            return 0
        self._pending.extend(raw)
        stride = self.chunk_samples * SAMPLE_WIDTH
        while len(self._pending) >= stride:
            self._emit(bytes(self._pending[:stride]))
            del self._pending[:stride]
        return len(raw) // SAMPLE_WIDTH

    def flush(self) -> int:
        """Force the partial chunk out. Returns samples flushed."""
        if self._closed or not self._pending:
            return 0
        block = bytes(self._pending)
        self._pending.clear()
        self._emit(block)
        return len(block) // SAMPLE_WIDTH

    def _emit(self, block: bytes) -> None:
        """Append one chunk. The counters advance ONLY on a complete write.

        Two ordering rules the deterministic fault campaign (D0.012a) forced
        out into the open, both of which produced silently-unreadable audio
        before they were fixed:

        1. `_sequence`/`_samples_written` are advanced *after* the bytes are
           all down, never before. Bumping them first and failing left the next
           chunk claiming sequence N+2 and a sample offset that skipped a
           second, so `read_pcm_index` saw a sequence gap and refused the whole
           file.
        2. A SHORT write is truncated away immediately. Leaving the fragment
           meant the next chunk landed behind an unparseable header, so every
           subsequent second of the meeting became invisible to the reader —
           the exact "torn tail hides committed work" failure this layer
           exists to prevent.

        An fsync failure is different: the record is structurally complete on
        disk, so the counters DO advance (the next chunk must not reuse that
        offset) and the error is re-raised so the caller knows durability was
        not confirmed.
        """
        count = len(block) // SAMPLE_WIDTH
        payload = CHUNK_HEADER.pack(self._samples_written, count) + block
        blob = encode_record(self.codec, self._sequence + 1, payload)
        before = os.lseek(self._fd, 0, os.SEEK_END)
        storage_faults.checkpoint(_P_PCM_APPEND)
        try:
            written = storage_v3._write_all(self._fd, blob, _P_PCM_APPEND)
        except BaseException:
            self._truncate_to(before)
            raise
        if written != len(blob):
            self._truncate_to(before)
            raise PcmStorageError(
                f"short PCM append: {written}/{len(blob)} bytes")
        self._sequence += 1
        self._samples_written += count
        storage_faults.checkpoint(_P_PCM_FSYNC)
        os.fsync(self._fd)

    def _truncate_to(self, size: int) -> None:
        """Remove a fragment left by a failed append. Best effort: if this
        cannot run, `_resume()`/`read_pcm_index` still report the torn tail
        rather than pretending the file is whole."""
        try:
            if os.lseek(self._fd, 0, os.SEEK_END) > size:
                os.ftruncate(self._fd, size)
                os.fsync(self._fd)
        except OSError:                          # pragma: no cover - defensive
            pass

    def close(self) -> int:
        """Flush, fsync, close. Returns the total durable sample count."""
        if self._closed:
            return self._samples_written
        try:
            self.flush()
            storage_faults.checkpoint(_P_PCM_CLOSE)
            os.fsync(self._fd)
        finally:
            self._closed = True
            os.close(self._fd)
        return self._samples_written

    def __enter__(self) -> "ChunkedPCMWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _as_s16le(samples) -> bytes:
    if samples is None:
        return b""
    raw_bytes = getattr(samples, "bytes", None)     # CanonicalPCM16
    if isinstance(raw_bytes, (bytes, bytearray)):
        return bytes(raw_bytes)
    if isinstance(samples, (bytes, bytearray, memoryview)):
        raw = bytes(samples)
        if len(raw) % SAMPLE_WIDTH:
            raise PcmStorageError("s16le payload has an odd byte count")
        return raw
    array = np.asarray(samples)
    if array.dtype.kind == "i" and array.dtype.itemsize == SAMPLE_WIDTH:
        return np.ascontiguousarray(array, dtype="<i2").tobytes()
    floats = np.asarray(array, dtype=np.float32)
    return (np.clip(floats, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


# --------------------------------------------------------------------------
# Reader / index.
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ChunkRef:
    """One chunk's position, derived from framing alone (no decryption)."""

    index: int
    byte_offset: int
    byte_size: int
    start_sample: int
    sample_count: int

    @property
    def end_sample(self) -> int:
        return self.start_sample + self.sample_count


@dataclass
class PcmIndex:
    chunks: list[ChunkRef] = field(default_factory=list)
    good_bytes: int = 0
    torn_bytes: int = 0
    torn_reason: str | None = None

    @property
    def total_samples(self) -> int:
        return self.chunks[-1].end_sample if self.chunks else 0

    @property
    def duration_seconds(self) -> float:
        return self.total_samples / float(SAMPLE_RATE)


def read_pcm_index(path: str, codec: StorageCodec) -> PcmIndex:
    """Build the sample-offset index WITHOUT decrypting a single chunk.

    Only the envelope headers are parsed. This is what makes seeking into an
    eight-hour encrypted recording cheap, and it is only sound because every
    codec in this layer is length-preserving (`encode_record` enforces that).
    """
    index = PcmIndex()
    try:
        size = os.path.getsize(path)
    except OSError:
        return index
    with open(path, "rb") as handle:
        offset = 0
        sample_cursor = 0
        while offset < size:
            header = handle.read(HEADER_SIZE)
            if len(header) < HEADER_SIZE:
                index.torn_reason = "truncated chunk header"
                break
            magic, codec_id, flags, reserved, sequence, length, _nonce = \
                HEADER_STRUCT.unpack(header)
            if magic != MAGIC or flags or reserved:
                index.torn_reason = "bad chunk framing"
                break
            if codec_id != codec.info.codec_id:
                raise PcmStorageError(
                    f"{path} was written by codec {codec_id}, reader has "
                    f"{codec.info.codec_id}")
            total = HEADER_SIZE + length + TAG_SIZE
            if offset + total > size:
                index.torn_reason = "truncated chunk body"
                break
            if length < CHUNK_HEADER_SIZE or (length - CHUNK_HEADER_SIZE) % SAMPLE_WIDTH:
                index.torn_reason = "chunk payload is not whole samples"
                break
            if sequence != len(index.chunks) + 1:
                raise PcmStorageError(
                    f"{path}: chunk sequence gap at byte {offset} "
                    f"(expected {len(index.chunks) + 1}, found {sequence})")
            count = (length - CHUNK_HEADER_SIZE) // SAMPLE_WIDTH
            index.chunks.append(ChunkRef(
                index=len(index.chunks), byte_offset=offset, byte_size=total,
                start_sample=sample_cursor, sample_count=count))
            sample_cursor += count
            offset += total
            handle.seek(offset)
        index.good_bytes = offset
        index.torn_bytes = size - offset
        if not index.torn_bytes:
            index.torn_reason = None
    return index


@dataclass
class PcmReadResult:
    samples: np.ndarray
    start_sample: int
    torn_bytes: int
    torn_reason: str | None


def read_chunk(path: str, codec: StorageCodec, ref: ChunkRef) -> np.ndarray:
    """Decrypt, authenticate, and reconcile one chunk.

    The in-payload offsets are compared against the framing-derived index. If
    they disagree the file is internally inconsistent, and continuing would
    hand the caller audio from the wrong point in the meeting — so it raises
    rather than returning plausible-looking wrong data.
    """
    with open(path, "rb") as handle:
        handle.seek(ref.byte_offset)
        blob = handle.read(ref.byte_size)
    record = decode_record(codec, blob, 0)
    payload = record.payload
    if len(payload) < CHUNK_HEADER_SIZE:
        raise PcmStorageError("chunk payload is shorter than its header")
    start_sample, sample_count = CHUNK_HEADER.unpack_from(payload, 0)
    body = payload[CHUNK_HEADER_SIZE:]
    if sample_count * SAMPLE_WIDTH != len(body):
        raise PcmStorageError(
            f"chunk {ref.index} declares {sample_count} samples but carries "
            f"{len(body) // SAMPLE_WIDTH}")
    if sample_count != ref.sample_count or start_sample != ref.start_sample:
        raise PcmStorageError(
            f"chunk {ref.index} offsets do not reconcile: payload says "
            f"[{start_sample}, +{sample_count}), index says "
            f"[{ref.start_sample}, +{ref.sample_count})")
    return np.frombuffer(body, dtype="<i2")


def iter_samples(path: str, codec: StorageCodec, *,
                 index: PcmIndex | None = None) -> Iterator[np.ndarray]:
    """Yield the whole stream chunk by chunk. O(chunk) memory."""
    index = index if index is not None else read_pcm_index(path, codec)
    for ref in index.chunks:
        yield read_chunk(path, codec, ref)


def read_span(path: str, codec: StorageCodec, start_sample: int,
              end_sample: int, *, index: PcmIndex | None = None
              ) -> PcmReadResult:
    """Random access by ABSOLUTE sample offset.

    Sample offsets, not seconds: seconds are a float view of an integer fact,
    and every rounding of them is a chance to cite the wrong audio. Evidence
    pins (notes.py / citations.py) are sample spans for the same reason.
    """
    index = index if index is not None else read_pcm_index(path, codec)
    start = max(0, int(start_sample))
    end = max(start, int(end_sample))
    pieces: list[np.ndarray] = []
    for ref in index.chunks:
        if ref.end_sample <= start:
            continue
        if ref.start_sample >= end:
            break
        block = read_chunk(path, codec, ref)
        lo = max(0, start - ref.start_sample)
        hi = min(len(block), end - ref.start_sample)
        if hi > lo:
            pieces.append(block[lo:hi])
    samples = (np.concatenate(pieces) if pieces
               else np.zeros(0, dtype="<i2"))
    return PcmReadResult(samples=samples, start_sample=start,
                         torn_bytes=index.torn_bytes,
                         torn_reason=index.torn_reason)


# --------------------------------------------------------------------------
# D0.011 — streaming export.
# --------------------------------------------------------------------------

def stream_wav(pcm_path: str, wav_path: str, codec: StorageCodec, *,
               index: PcmIndex | None = None) -> int:
    """Write a lossless WAV from a chunked stream. Returns frames written.

    Written to a temp name and atomically renamed, so a crash mid-export never
    leaves a half-written `audio.wav` that a later run would treat as the
    finished article and stop trying to recover.
    """
    index = index if index is not None else read_pcm_index(pcm_path, codec)
    tmp = f"{wav_path}.tmp-{os.getpid()}"
    frames = 0
    with open(tmp, "wb") as raw:
        with wave.open(raw, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(SAMPLE_WIDTH)
            out.setframerate(SAMPLE_RATE)
            for ref in index.chunks:
                block = read_chunk(pcm_path, codec, ref)
                storage_faults.checkpoint(_P_WAV_WRITE)
                out.writeframes(block.tobytes())
                frames += len(block)
        raw.flush()
        os.fsync(raw.fileno())
    storage_faults.checkpoint(_P_WAV_COMMIT)
    os.replace(tmp, wav_path)
    fsync_dir(os.path.dirname(os.path.abspath(wav_path)) or ".")
    return frames


def stream_mix_wav(pcm_paths: dict[str, str], wav_path: str,
                   codec: StorageCodec) -> int:
    """Mix several channel streams into one WAV, block by block.

    Sums in int32 and clips once at the end of each block: summing in int16
    would wrap a loud passage into a burst of noise, and a manufacturing
    meeting where someone raises their voice is not an edge case.
    """
    indexes = {channel: read_pcm_index(path, codec)
               for channel, path in pcm_paths.items() if os.path.isfile(path)}
    if not indexes:
        raise PcmStorageError("no channel streams to mix")
    total = max(idx.total_samples for idx in indexes.values())
    tmp = f"{wav_path}.tmp-{os.getpid()}"
    written = 0
    with open(tmp, "wb") as raw:
        with wave.open(raw, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(SAMPLE_WIDTH)
            out.setframerate(SAMPLE_RATE)
            cursor = 0
            while cursor < total:
                stop = min(total, cursor + EXPORT_BLOCK_SAMPLES)
                accumulator = np.zeros(stop - cursor, dtype=np.int32)
                for channel, idx in indexes.items():
                    piece = read_span(pcm_paths[channel], codec, cursor, stop,
                                      index=idx).samples
                    if len(piece):
                        accumulator[:len(piece)] += piece.astype(np.int32)
                block = np.clip(accumulator, -32768, 32767).astype("<i2")
                storage_faults.checkpoint(_P_WAV_WRITE)
                out.writeframes(block.tobytes())
                written += len(block)
                cursor = stop
        raw.flush()
        os.fsync(raw.fileno())
    storage_faults.checkpoint(_P_WAV_COMMIT)
    os.replace(tmp, wav_path)
    fsync_dir(os.path.dirname(os.path.abspath(wav_path)) or ".")
    return written


def export_mp3(wav_path: str, mp3_path: str, *, bitrate: str = "64k",
               ffmpeg: str | None = None) -> str | None:
    """Optional lossy convenience copy. None on any failure.

    M2.010: "lossless PCM/transcript always higher priority · encoder failure
    cannot fail audio". So this swallows every error by design — the WAV is
    already durable, and an ffmpeg that is missing or crashes must not be able
    to turn a successful recording into a failed one.
    """
    if not os.path.isfile(wav_path):
        return None
    if ffmpeg is None:
        try:
            from ffmpeg_util import find_ffmpeg
            ffmpeg = find_ffmpeg()
        except Exception:
            ffmpeg = None
    if not ffmpeg:
        return None
    try:
        result = subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", wav_path,
             "-codec:a", "libmp3lame", "-b:a", bitrate, mp3_path],
            capture_output=True, timeout=600, check=False)
    except Exception:
        return None
    if result.returncode != 0 or not os.path.isfile(mp3_path):
        return None
    return mp3_path


def reconcile(path: str, codec: StorageCodec, expected_samples: int
              ) -> tuple[bool, dict]:
    """D0.006's acceptance in one call: do the on-disk samples match what the
    capture path believes it wrote?

    Returns (ok, report). The report always names the discrepancy in SAMPLES,
    not seconds, and includes the torn tail separately — "we lost 0.7 s to an
    interrupted append" and "we are missing 40 minutes" must never look the
    same to whoever reads this.
    """
    index = read_pcm_index(path, codec)
    on_disk = index.total_samples
    report = {
        "path": path,
        "expected_samples": int(expected_samples),
        "durable_samples": on_disk,
        "missing_samples": int(expected_samples) - on_disk,
        "chunks": len(index.chunks),
        "torn_bytes": index.torn_bytes,
        "torn_reason": index.torn_reason,
    }
    return (report["missing_samples"] == 0 and index.torn_bytes == 0), report


def verify_all_chunks(path: str, codec: StorageCodec) -> tuple[int, dict]:
    """Authenticate every chunk. Returns (samples_verified, report).

    This is the "authenticated recovery" half of D0.006: after a crash the
    caller can prove the surviving audio is exactly what was captured, rather
    than assuming it because the file size looked plausible.
    """
    index = read_pcm_index(path, codec)
    verified = 0
    failure: str | None = None
    for ref in index.chunks:
        try:
            verified += len(read_chunk(path, codec, ref))
        except (StorageCodecError, PcmStorageError) as exc:
            failure = f"chunk {ref.index}: {exc}"
            break
    return verified, {
        "chunks": len(index.chunks),
        "verified_samples": verified,
        "torn_bytes": index.torn_bytes,
        "torn_reason": index.torn_reason,
        "failure": failure,
    }
