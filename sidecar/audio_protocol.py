"""Portable, versioned audio wire protocol used by native capture helpers.

Protocol 1 is raw mono s16le. Protocol 2 prepends an unsigned little-endian
monotonic nanosecond timestamp. Protocol 3 uses a fixed 80-byte header and is
the production contract for Windows capture and future macOS helpers.

The parser is dependency-free and deliberately strict: corrupt metadata never
gets reinterpreted as PCM. All clocks are monotonic and contain no wall-clock
or user-content information.
"""
from __future__ import annotations

import collections
import json
import os
import struct
import sys
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np


MAGIC = b"MBT3"
VERSION = 3
SOURCE_IDS = {"mic": 1, "system": 2}
SOURCE_NAMES = {value: key for key, value in SOURCE_IDS.items()}

EOS_GAP_FIELDS = ("lost_ms", "largest_lost_ms", "quiet_ms")

FLAG_SILENT = 1 << 0
FLAG_DISCONTINUITY = 1 << 1
FLAG_TIMESTAMP_ERROR = 1 << 2
FLAG_DEVICE_CHANGED = 1 << 3
KNOWN_FLAGS = (
    FLAG_SILENT | FLAG_DISCONTINUITY | FLAG_TIMESTAMP_ERROR | FLAG_DEVICE_CHANGED
)
MAX_FRAME_COUNT = 16_000  # one second at the fixed output rate
MIN_NATIVE_SAMPLE_RATE = 8_000
MAX_NATIVE_SAMPLE_RATE = 384_000

# magic, version, source, header length, session UUID, stream epoch, sequence,
# capture time, device frame position, session output start sample, native rate,
# output rate, output frame count, flags
HEADER = struct.Struct("<4sBBH16sQQQQQIIII")


class AudioProtocolError(ValueError):
    """The frame cannot be trusted as a complete protocol message."""


CAPTURE_BACKENDS = {"wasapi", "replay", "macos-audio-tap", "macos-coreaudio"}


class CaptureProtocolV3State(str, Enum):
    """Normative state of one authenticated protocol-v3 capture connection."""

    EXPECT_HELLO = "expect_hello"
    WAIT_AUTHORIZE = "wait_authorize"
    WAIT_READY = "wait_ready"
    READY = "ready"
    STREAMING = "streaming"
    EOS_RECEIVED = "eos_received"
    ACKED = "acked"


class CaptureProtocolV3StateMachine:
    """Fail-closed ordering and identity validation for a capture connection.

    Authentication is owned by the WebSocket transport and precedes this
    machine.  Once authenticated, the only accepted production sequence is:

        hello -> authorize -> ready -> [audio ...] -> EOS -> ack

    The hello acknowledgement is a transport receipt and intentionally does
    not change state.  Audio is optional so a legitimately silent capture can
    move directly from ``ready`` to EOS.
    """

    def __init__(self) -> None:
        self.state = CaptureProtocolV3State.EXPECT_HELLO
        self.source: str | None = None
        self.session_id: str | None = None
        self.stream_epoch: int | None = None
        self.final_sample_count: int | None = None
        self.eos_nonce: str | None = None
        self.last_sequence: int | None = None
        self.last_sample_end: int | None = None
        self._last_frame: AudioFrame | None = None

    def _require(self, event: str, *allowed: CaptureProtocolV3State) -> None:
        if self.state not in allowed:
            raise AudioProtocolError(
                f"invalid capture protocol-v3 transition: {self.state.value} -> {event}"
            )

    def _require_identity(
        self, *, session_id: object, source: object | None = None,
        stream_epoch: object | None = None,
    ) -> None:
        if session_id != self.session_id:
            raise AudioProtocolError("capture protocol-v3 session identity mismatch")
        if source is not None and source != self.source:
            raise AudioProtocolError("capture protocol-v3 source identity mismatch")
        if stream_epoch is not None and stream_epoch != self.stream_epoch:
            raise AudioProtocolError("capture protocol-v3 stream epoch mismatch")

    def hello(self, value: dict[str, Any]) -> dict[str, Any]:
        self._require("hello", CaptureProtocolV3State.EXPECT_HELLO)
        normalized = validate_capture_hello(value)
        self.source = normalized["source"]
        self.session_id = normalized["session_id"]
        self.stream_epoch = normalized["stream_epoch"]
        self.state = CaptureProtocolV3State.WAIT_AUTHORIZE
        return normalized

    def can_authorize(self, session_id: object, source: object | None = None) -> bool:
        return (
            self.state == CaptureProtocolV3State.WAIT_AUTHORIZE
            and session_id == self.session_id
            and (source is None or source == self.source)
        )

    def authorize(self, value: dict[str, Any]) -> None:
        self._require("authorize", CaptureProtocolV3State.WAIT_AUTHORIZE)
        if set(value) != {"type", "session_id"} or value.get("type") != "capture_start":
            raise AudioProtocolError("invalid protocol-v3 capture authorization")
        self._require_identity(session_id=value.get("session_id"))
        self.state = CaptureProtocolV3State.WAIT_READY

    def ready(self, value: dict[str, Any]) -> None:
        self._require("ready", CaptureProtocolV3State.WAIT_READY)
        if set(value) != {"type", "session_id", "source", "stream_epoch"}:
            raise AudioProtocolError("invalid protocol-v3 capture ready message")
        if value.get("type") != "capture_started":
            raise AudioProtocolError("invalid protocol-v3 capture ready message")
        self._require_identity(
            session_id=value.get("session_id"),
            source=value.get("source"),
            stream_epoch=value.get("stream_epoch"),
        )
        self.state = CaptureProtocolV3State.READY

    def audio(self, frame: "AudioFrame") -> None:
        self._require(
            "audio", CaptureProtocolV3State.READY,
            CaptureProtocolV3State.STREAMING,
        )
        if frame.protocol != VERSION:
            raise AudioProtocolError("state machine accepts protocol-v3 audio only")
        self._require_identity(
            session_id=frame.session_id,
            source=frame.source,
            stream_epoch=frame.stream_epoch,
        )
        previous = None
        if self.last_sequence is not None and self.last_sample_end is not None:
            # Only the identity/count fields participate in reconciliation.
            # Retaining the immutable full frame avoids a second, divergent
            # continuity implementation in this state machine.
            previous = self._last_frame
        reconcile_frame_identity(previous, frame)
        self.last_sequence = frame.sequence
        self.last_sample_end = (frame.start_sample or 0) + frame.frame_count
        self._last_frame = frame
        self.state = CaptureProtocolV3State.STREAMING

    def eos(self, value: dict[str, Any]) -> None:
        self._require(
            "eos", CaptureProtocolV3State.READY,
            CaptureProtocolV3State.STREAMING,
        )
        required = {
            "type", "session_id", "source", "stream_epoch", "sequence",
            "final_sample_count", "dropped_chunks",
        }
        # The Windows capture helper also says how much audio had gaps.
        gaps = set(EOS_GAP_FIELDS) if os.name == "nt" and set(EOS_GAP_FIELDS) <= set(value) else set()
        keys = set(value) - gaps
        if keys not in (required, required | {"eos_nonce"}) or value.get("type") != "audio_eos":
            raise AudioProtocolError("invalid protocol-v3 audio EOS message")
        eos_nonce = value.get("eos_nonce")
        if "eos_nonce" in value:
            if type(eos_nonce) is not str:
                raise AudioProtocolError("invalid protocol-v3 audio EOS nonce")
            try:
                canonical_nonce = str(uuid.UUID(eos_nonce))
            except ValueError as exc:
                raise AudioProtocolError("invalid protocol-v3 audio EOS nonce") from exc
            if canonical_nonce != eos_nonce:
                raise AudioProtocolError("invalid protocol-v3 audio EOS nonce")
        if type(value["source"]) is not str or value["source"] not in SOURCE_IDS:
            raise AudioProtocolError("invalid protocol-v3 audio EOS source")
        epoch = value["stream_epoch"]
        if type(epoch) is not int or not 0 <= epoch <= (1 << 64) - 1:
            raise AudioProtocolError("invalid protocol-v3 audio EOS stream epoch")
        self._require_identity(
            session_id=value.get("session_id"),
            source=value.get("source"),
            stream_epoch=value.get("stream_epoch"),
        )
        for field in ("sequence", "final_sample_count", "dropped_chunks", *sorted(gaps)):
            field_value = value.get(field)
            if (
                not isinstance(field_value, int)
                or isinstance(field_value, bool)
                or field_value < 0
                or field_value > (1 << 64) - 1
            ):
                raise AudioProtocolError(
                    f"invalid protocol-v3 audio EOS {field}"
                )
        expected_sequence = (
            0 if self.last_sequence is None else self.last_sequence + 1
        )
        if value["sequence"] != expected_sequence:
            raise AudioProtocolError(
                "capture protocol-v3 replayed or out-of-order audio EOS"
            )
        if (
            self.last_sample_end is not None
            and value["final_sample_count"] != self.last_sample_end
        ):
            raise AudioProtocolError(
                "capture protocol-v3 EOS final sample count mismatch"
            )
        self.final_sample_count = value["final_sample_count"]
        self.eos_nonce = eos_nonce
        self.state = CaptureProtocolV3State.EOS_RECEIVED

    def ack(self, value: dict[str, Any]) -> None:
        self._require("ack", CaptureProtocolV3State.EOS_RECEIVED)
        required = {"type", "session_id", "source", "final_sample_count"}
        if self.eos_nonce is not None:
            required.add("eos_nonce")
        if set(value) != required or value.get("type") != "audio_eos_ack":
            raise AudioProtocolError("invalid protocol-v3 audio EOS acknowledgement")
        if type(value["source"]) is not str or value["source"] not in SOURCE_IDS:
            raise AudioProtocolError("invalid protocol-v3 audio EOS acknowledgement source")
        self._require_identity(
            session_id=value.get("session_id"), source=value.get("source")
        )
        count = value.get("final_sample_count")
        if (
            type(count) is not int or not 0 <= count <= (1 << 64) - 1
            or count != self.final_sample_count
        ):
            raise AudioProtocolError(
                "capture protocol-v3 EOS acknowledgement sample count mismatch"
            )
        if self.eos_nonce is not None and (
            type(value.get("eos_nonce")) is not str
            or value["eos_nonce"] != self.eos_nonce
        ):
            raise AudioProtocolError("capture protocol-v3 EOS acknowledgement nonce mismatch")
        self.state = CaptureProtocolV3State.ACKED


class CaptureProtocolV3Admission:
    """Session-scoped helper ownership and reconnect/replay protection.

    WebSocket authentication proves that a client knows the app's bearer
    token.  This registry additionally binds one live connection to each
    capture source and permanently consumes every announced stream epoch for
    that session.  A replacement helper must preserve its declared device
    identity, advance the epoch, and mark its first frame discontinuous.
    """

    def __init__(self) -> None:
        self._active_by_source: dict[str, tuple[object, tuple[str, str]]] = {}
        self._identity: dict[tuple[str, str], tuple[object, ...]] = {}
        self._epochs: dict[tuple[str, str], set[int]] = {}
        self._requires_discontinuity: set[tuple[str, str, int]] = set()
        self._last_frame_by_stream: dict[tuple[str, str], AudioFrame] = {}

    @staticmethod
    def _helper_identity(hello: dict[str, Any]) -> tuple[object, ...]:
        capabilities = hello["capabilities"]
        return (
            capabilities["backend"],
            capabilities["device_id"],
            capabilities["loopback"],
            hello["clock"],
            hello["pcm"],
            hello["sample_rate"],
            hello["channels"],
        )

    def preflight(
        self, hello: dict[str, Any], owner: object, *,
        active_session_id: str | None, recording: bool,
    ) -> tuple[
        str, str, int, tuple[str, str], tuple[object, ...], bool
    ]:
        """Validate one admission without mutating shared ownership state.

        The WebSocket layer publishes its exact lane/generation authority after
        this preflight and before calling :meth:`commit_admission`. Expected
        duplicate/stale/identity errors therefore consume neither an epoch nor a
        terminal object, while any unexpected commit failure is classifiable by
        the already-published guard.
        """
        session_id = hello["session_id"]
        source = hello["source"]
        epoch = hello["stream_epoch"]
        key = (session_id, source)

        if recording and session_id != active_session_id:
            raise AudioProtocolError("stale capture helper session rejected")

        active = self._active_by_source.get(source)
        if active is not None and active[0] is not owner:
            raise AudioProtocolError("duplicate capture helper rejected")

        identity = self._helper_identity(hello)
        established_identity = self._identity.get(key)
        if established_identity is not None and identity != established_identity:
            raise AudioProtocolError("capture helper identity changed during session")

        epochs = self._epochs.get(key)
        if epochs is None:
            epochs = set()
        if epoch in epochs:
            raise AudioProtocolError("reused capture stream epoch rejected")
        if epochs and epoch <= max(epochs):
            raise AudioProtocolError("stale capture stream epoch rejected")

        return (
            session_id, source, epoch, key, identity, bool(epochs))

    def commit_admission(
        self,
        plan: tuple[
            str, str, int, tuple[str, str], tuple[object, ...], bool
        ],
        owner: object,
    ) -> None:
        """Mutate shared ownership only after caller authority publication."""
        session_id, source, epoch, key, identity, reconnect = plan
        epochs = self._epochs.get(key)
        if epochs is None:
            epochs = set()
            self._epochs[key] = epochs

        if reconnect:
            self._requires_discontinuity.add((session_id, source, epoch))
        epochs.add(epoch)
        self._identity.setdefault(key, identity)
        self._active_by_source[source] = (owner, key)

    def admit(
        self, hello: dict[str, Any], owner: object, *,
        active_session_id: str | None, recording: bool,
    ) -> None:
        """Compatibility one-shot admission for non-handler callers."""
        plan = self.preflight(
            hello, owner, active_session_id=active_session_id,
            recording=recording)
        self.commit_admission(plan, owner)

    def validate_audio(
        self, owner: object, frame: "AudioFrame"
    ) -> "FrameReconciliation":
        key = (str(frame.session_id), frame.source)
        active = self._active_by_source.get(frame.source)
        if active != (owner, key):
            raise AudioProtocolError("stale capture helper audio rejected")
        pending = (key[0], key[1], frame.stream_epoch)
        previous = self._last_frame_by_stream.get(key)
        reconciliation = reconcile_frame_identity(
            previous,
            frame,
            require_epoch_start=pending in self._requires_discontinuity,
        )
        if pending in self._requires_discontinuity:
            self._requires_discontinuity.remove(pending)
        self._last_frame_by_stream[key] = frame
        return reconciliation

    def active_sources(self) -> set[str]:
        """Capture sources with a live, admitted helper connection right now."""
        return set(self._active_by_source)

    def release(self, owner: object) -> str | None:
        for source, active in tuple(self._active_by_source.items()):
            if active[0] is owner:
                del self._active_by_source[source]
                return source
        return None


def validate_capture_hello(value: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize the complete protocol-v3 capture identity."""
    required = {
        "type", "source", "proto", "clock", "pcm", "sample_rate", "channels",
        "session_id", "stream_epoch", "capabilities",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise AudioProtocolError("protocol-v3 hello has missing or unknown fields")
    if value["type"] != "hello" or value["proto"] != VERSION:
        raise AudioProtocolError("protocol-v3 hello has invalid type or version")
    if value["source"] not in SOURCE_IDS:
        raise AudioProtocolError("protocol-v3 hello has invalid source")
    if (
        value["clock"] != "wasapi-qpc-100ns"
        or value["pcm"] != "s16le"
        or value["sample_rate"] != 16_000
        or value["channels"] != 1
    ):
        raise AudioProtocolError("protocol-v3 hello has invalid audio format")
    if (
        not isinstance(value["stream_epoch"], int)
        or isinstance(value["stream_epoch"], bool)
        or value["stream_epoch"] < 0
        or value["stream_epoch"] > (1 << 64) - 1
    ):
        raise AudioProtocolError("protocol-v3 hello has invalid stream epoch")
    try:
        session_id = str(uuid.UUID(str(value["session_id"])))
    except (ValueError, AttributeError) as exc:
        raise AudioProtocolError("protocol-v3 hello has invalid session_id") from exc
    capabilities = value["capabilities"]
    capability_fields = {
        "backend", "device_id", "loopback", "discontinuity_reporting",
        "timestamp_domain",
    }
    if not isinstance(capabilities, dict) or set(capabilities) != capability_fields:
        raise AudioProtocolError("protocol-v3 hello has invalid capabilities")
    if capabilities["backend"] not in CAPTURE_BACKENDS:
        raise AudioProtocolError("protocol-v3 hello has invalid backend")
    if not isinstance(capabilities["device_id"], str) or not capabilities["device_id"]:
        raise AudioProtocolError("protocol-v3 hello has invalid device_id")
    if (
        not isinstance(capabilities["loopback"], bool)
        or not isinstance(capabilities["discontinuity_reporting"], bool)
        or capabilities["discontinuity_reporting"] is not True
        or capabilities["timestamp_domain"] != value["clock"]
    ):
        raise AudioProtocolError("protocol-v3 hello has contradictory capabilities")
    normalized = dict(value)
    normalized["session_id"] = session_id
    return normalized


@dataclass(frozen=True)
class AudioFrame:
    protocol: int
    source: str
    session_id: str | None
    stream_epoch: int
    sequence: int | None
    capture_time: int | None
    clock: str | None
    device_position: int | None
    start_sample: int | None
    native_sample_rate: int
    output_sample_rate: int
    frame_count: int
    flags: int
    pcm: bytes

    @property
    def discontinuity(self) -> bool:
        return bool(self.flags & FLAG_DISCONTINUITY)


@dataclass(frozen=True)
class FrameReconciliation:
    """Deterministic identity and sample-position reconciliation for one frame.

    ``start_sample`` is a session/channel coordinate, so it does not reset
    when a helper restarts.  ``sequence`` is scoped to an epoch and may reset
    only when the epoch advances.  The returned deltas make every declared
    gap/overlap machine-readable; invalid or silent transitions raise instead
    of being guessed or repaired.
    """

    session_id: str
    source: str
    stream_epoch: int
    sequence: int
    expected_sequence: int | None
    start_sample: int
    expected_start_sample: int | None
    sequence_delta: int
    sample_delta: int
    missing_samples: int
    overlap_samples: int
    epoch_transition: bool
    declared_discontinuity: bool
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "source": self.source,
            "stream_epoch": self.stream_epoch,
            "sequence": self.sequence,
            "expected_sequence": self.expected_sequence,
            "start_sample": self.start_sample,
            "expected_start_sample": self.expected_start_sample,
            "sequence_delta": self.sequence_delta,
            "sample_delta": self.sample_delta,
            "missing_samples": self.missing_samples,
            "overlap_samples": self.overlap_samples,
            "epoch_transition": self.epoch_transition,
            "declared_discontinuity": self.declared_discontinuity,
            "reasons": list(self.reasons),
        }


def reconcile_frame_identity(
    previous: AudioFrame | None,
    current: AudioFrame,
    *,
    require_epoch_start: bool = False,
) -> FrameReconciliation:
    """Reconcile epoch, sequence, and session sample coordinates fail-closed.

    A same-epoch sequence/sample mismatch is accepted only when the producer
    explicitly sets ``FLAG_DISCONTINUITY``.  Across helper reconnects the
    epoch must advance, sequence must restart at zero, and the first frame
    must declare discontinuity.  Sample positions remain session-relative,
    making loss and overlap across a process restart observable.
    """
    if current.protocol != VERSION:
        raise AudioProtocolError("frame reconciliation accepts protocol-v3 only")
    if (
        current.session_id is None
        or current.sequence is None
        or current.start_sample is None
    ):
        raise AudioProtocolError("protocol-v3 frame identity is incomplete")

    expected_sequence: int | None = None
    expected_start: int | None = None
    sequence_delta = 0
    sample_delta = 0
    epoch_transition = False
    reasons: list[str] = []

    if previous is not None:
        if previous.protocol != VERSION:
            raise AudioProtocolError("cannot reconcile protocol-v3 against legacy frame")
        if current.session_id != previous.session_id or current.source != previous.source:
            raise AudioProtocolError("frame reconciliation identity mismatch")
        if current.stream_epoch < previous.stream_epoch:
            raise AudioProtocolError("capture protocol-v3 stream epoch regressed")
        if current.stream_epoch == previous.stream_epoch:
            expected_sequence = int(previous.sequence or 0) + 1
        else:
            epoch_transition = True
            expected_sequence = 0
            reasons.append("epoch_transition")
        expected_start = int(previous.start_sample or 0) + previous.frame_count
    elif require_epoch_start:
        expected_sequence = 0

    if expected_sequence is not None:
        sequence_delta = current.sequence - expected_sequence
        if sequence_delta < 0:
            raise AudioProtocolError(
                "capture protocol-v3 replayed or out-of-order audio frame"
            )
        if sequence_delta:
            reasons.append("sequence_gap")

    if expected_start is not None:
        sample_delta = current.start_sample - expected_start
        if sample_delta > 0:
            reasons.append("sample_gap")
        elif sample_delta < 0:
            reasons.append("sample_overlap")

    if epoch_transition or require_epoch_start:
        if current.sequence != 0:
            raise AudioProtocolError(
                "capture protocol-v3 epoch must begin at sequence zero"
            )
        if not current.discontinuity:
            raise AudioProtocolError(
                "reconnected capture helper must declare discontinuity"
            )
    elif (sequence_delta or sample_delta) and not current.discontinuity:
        raise AudioProtocolError(
            "capture protocol-v3 sequence/sample gap requires discontinuity"
        )

    if current.discontinuity:
        reasons.append("declared_discontinuity")
    return FrameReconciliation(
        session_id=current.session_id,
        source=current.source,
        stream_epoch=current.stream_epoch,
        sequence=current.sequence,
        expected_sequence=expected_sequence,
        start_sample=current.start_sample,
        expected_start_sample=expected_start,
        sequence_delta=sequence_delta,
        sample_delta=sample_delta,
        missing_samples=max(0, sample_delta),
        overlap_samples=max(0, -sample_delta),
        epoch_transition=epoch_transition,
        declared_discontinuity=current.discontinuity,
        reasons=tuple(dict.fromkeys(reasons)),
    )


def pack_v3(
    pcm: bytes,
    *,
    source: str,
    session_id: str,
    stream_epoch: int,
    sequence: int,
    capture_time_100ns: int,
    device_position: int,
    start_sample: int,
    native_sample_rate: int,
    output_sample_rate: int = 16_000,
    flags: int = 0,
) -> bytes:
    if source not in SOURCE_IDS:
        raise AudioProtocolError(f"unsupported source {source!r}")
    if len(pcm) % 2:
        raise AudioProtocolError("s16le PCM payload has an odd byte count")
    frame_count = len(pcm) // 2
    if frame_count > MAX_FRAME_COUNT:
        raise AudioProtocolError("proto3 frame exceeds one second")
    if flags & ~KNOWN_FLAGS:
        raise AudioProtocolError("proto3 frame contains unknown flags")
    if not MIN_NATIVE_SAMPLE_RATE <= native_sample_rate <= MAX_NATIVE_SAMPLE_RATE:
        raise AudioProtocolError("proto3 native sample rate is outside declared limits")
    if min(stream_epoch, sequence, capture_time_100ns, device_position, start_sample,
           native_sample_rate, output_sample_rate) < 0:
        raise AudioProtocolError("protocol fields cannot be negative")
    try:
        session_bytes = uuid.UUID(session_id).bytes
    except (ValueError, AttributeError) as exc:
        raise AudioProtocolError("session_id must be a UUID") from exc
    return HEADER.pack(
        MAGIC, VERSION, SOURCE_IDS[source], HEADER.size, session_bytes,
        stream_epoch, sequence, capture_time_100ns, device_position, start_sample,
        native_sample_rate, output_sample_rate, frame_count, flags,
    ) + pcm


def parse_frame(payload: bytes, *, protocol: int, source: str,
                proto2_clock: str = "monotonic-ns") -> AudioFrame:
    if source not in SOURCE_IDS:
        raise AudioProtocolError(f"unsupported source {source!r}")
    if protocol <= 1:
        pcm = payload
        capture_time = None
        clock = None
    elif protocol == 2:
        if len(payload) < 8:
            raise AudioProtocolError("proto2 frame is shorter than its timestamp")
        capture_time = struct.unpack_from("<Q", payload)[0]
        clock = proto2_clock
        pcm = payload[8:]
    elif protocol == VERSION:
        if len(payload) < HEADER.size:
            raise AudioProtocolError("proto3 frame is shorter than its header")
        (magic, version, source_id, header_size, session_bytes, stream_epoch,
         sequence, capture_time, device_position, start_sample, native_rate,
         output_rate, frame_count, flags) = HEADER.unpack_from(payload)
        if magic != MAGIC or version != VERSION or header_size != HEADER.size:
            raise AudioProtocolError("invalid proto3 magic/version/header length")
        header_source = SOURCE_NAMES.get(source_id)
        if header_source != source:
            raise AudioProtocolError(
                f"proto3 source mismatch: hello={source}, frame={header_source}"
            )
        pcm = payload[header_size:]
        if output_rate != 16_000:
            raise AudioProtocolError("proto3 output must be 16 kHz mono s16le")
        if not MIN_NATIVE_SAMPLE_RATE <= native_rate <= MAX_NATIVE_SAMPLE_RATE:
            raise AudioProtocolError("proto3 native sample rate is outside declared limits")
        if frame_count > MAX_FRAME_COUNT:
            raise AudioProtocolError("proto3 frame exceeds one second")
        if flags & ~KNOWN_FLAGS:
            raise AudioProtocolError("proto3 frame contains unknown flags")
        if frame_count * 2 != len(pcm):
            raise AudioProtocolError("proto3 frame_count does not match PCM payload")
        return AudioFrame(
            protocol=VERSION, source=source, session_id=str(uuid.UUID(bytes=session_bytes)),
            stream_epoch=stream_epoch, sequence=sequence, capture_time=capture_time,
            clock="wasapi-qpc-100ns", device_position=device_position,
            start_sample=start_sample, native_sample_rate=native_rate,
            output_sample_rate=output_rate, frame_count=frame_count, flags=flags, pcm=pcm,
        )
    else:
        raise AudioProtocolError(f"unsupported audio protocol {protocol}")

    if len(pcm) % 2:
        raise AudioProtocolError("s16le PCM payload has an odd byte count")
    return AudioFrame(
        protocol=protocol, source=source, session_id=None, stream_epoch=0,
        sequence=None, capture_time=capture_time, clock=clock,
        device_position=None, start_sample=None, native_sample_rate=16_000,
        output_sample_rate=16_000, frame_count=len(pcm) // 2, flags=0, pcm=pcm,
    )


def validate_sequence(previous: AudioFrame | None, current: AudioFrame) -> list[str]:
    """Return explicit continuity diagnostics; never silently repairs audio."""
    if current.protocol != VERSION or previous is None or previous.protocol != VERSION:
        return []
    if current.stream_epoch != previous.stream_epoch:
        return []
    reasons: list[str] = []
    if current.sequence != (previous.sequence or 0) + 1:
        reasons.append("sequence_gap")
    expected_start = (previous.start_sample or 0) + previous.frame_count
    if current.start_sample != expected_start:
        reasons.append("sample_discontinuity")
    if current.capture_time is not None and previous.capture_time is not None:
        if current.capture_time < previous.capture_time:
            reasons.append("clock_regression")
    if reasons and not current.discontinuity:
        reasons.append("unflagged_discontinuity")
    return reasons


# WP-C2 (item #2, 2026-08-19 wave): signal-aware coverage accounting.
# Existing coverage_ratio/gap_events (protocol_handlers.py's
# `_capture_evidence`) only know whether samples ARRIVED at the expected
# rate -- a channel "covered" by digital-silence zero-stuffing looks
# identical to one covered by real speech (MASTER_CHECKLIST_2026-08-06.md
# item 0a: `gap_events: 0, coverage_ratio: 0.999746` on a capture that was
# 26% holes). The helpers and AudioTimeline additions below add a SIGNAL-
# aware view computed from the same frames align() already sees -- additive
# alongside the existing sample-count accounting; nothing here changes
# align()'s return value or any pre-existing counter.
NEAR_SILENT_DBFS_DEFAULT = -60.0


def zero_run_stats(samples: np.ndarray) -> tuple[int, int, int]:
    """Return (zero_sample_count, run_events, largest_run_samples) for one
    int16 sample array.

    A "run" is a maximal contiguous stretch of exact-zero samples -- the
    direct fingerprint of digital-silence zero-stuffing (item 0), distinct
    from ordinary quiet-but-real audio (small nonzero values). Pure and
    stateless. Mirrors the `_count_zero_runs` sketch in
    docs/plans/2026-08-17/01-capture-integrity.md's WP-C2 section (that plan
    targeted a downstream `CanonicalPCM16` object in protocol_handlers.py;
    this operates directly on AudioTimeline's own raw wire-frame samples so
    the accounting stays inside this module's ownership).
    """
    if samples.size == 0:
        return 0, 0, 0
    zero_mask = samples == 0
    zero_count = int(np.count_nonzero(zero_mask))
    if zero_count == 0:
        return 0, 0, 0
    if zero_count == samples.size:
        return zero_count, 1, zero_count
    edges = np.diff(zero_mask.astype(np.int8))
    starts = np.flatnonzero(edges == 1) + 1
    if zero_mask[0]:
        starts = np.insert(starts, 0, 0)
    ends = np.flatnonzero(edges == -1) + 1
    if zero_mask[-1]:
        ends = np.append(ends, len(zero_mask))
    lengths = ends - starts
    return zero_count, int(lengths.size), int(lengths.max())


def frame_dbfs(samples: np.ndarray) -> float:
    """Full-scale RMS in dB for one int16 sample array, floored at -120 for
    near-silent buffers so log10(0) can never escape as -inf.

    Same formula `vad_silero.py`'s `rejection_evidence()` uses for dBFS, but
    that module operates on post-decode float32 STT-domain audio -- a
    different data representation in a different module (the VAD subsystem,
    which this low-level wire-protocol module must not import). Duplicated
    rather than shared to keep that layering intact.
    """
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)) / 32768.0)
    return float(20.0 * np.log10(rms)) if rms > 1e-12 else -120.0


def capture_timeline_expected_sample(
    capture_time_100ns: int, origin_100ns: int, sample_rate: int,
) -> int:
    """Position a v3 capture timestamp using the live alignment clock."""
    return max(0, round(
        (capture_time_100ns - origin_100ns) * sample_rate / 10_000_000
    ))


class AudioTimeline:
    """Map timestamped streams onto one bounded 16 kHz session timeline.

    The class returns an alignment instruction instead of manipulating PCM so
    it remains deterministic and easy to test. Gaps are explicit zero
    padding; a genuine, large clock jump starts a new epoch rather than
    allocating unbounded silence.

    Capture-corruption root cause (2026-08-17, WP-C1; see
    ``docs/plans/2026-08-17/01-capture-integrity.md`` and
    ``MASTER_CHECKLIST_2026-08-06.md`` items 100-106): with zero deadband,
    any time ``expected - cursor`` went negative -- including from ordinary
    clock jitter (a scheduling delay on the native helper's capture queue,
    or a burst of back-to-back callbacks that each read the clock within
    microseconds of one another) -- this function silently discarded real
    captured audio to force the timeline back to what a momentarily-stale
    timestamp implied. That is indistinguishable, from this function alone,
    from a genuine duplicate/overlap, and the 17 Aug 2026 investigation found
    no reliable way for a capture_time-vs-cursor delta to ever tell the two
    apart. Given that, this class now treats the drop path as unsafe by
    default rather than attempting a classification it cannot make honestly:

    - ``deadband_samples`` absorbs jitter at or below the given magnitude
      before it is even considered a gap/overlap (default ``0`` -- matches
      legacy behaviour byte-for-byte; production wiring is expected to pass
      the configured deadband converted to samples, per WP-C1's
      chosen default of 30 ms / 480 samples at 16 kHz).
    - ``no_drop`` (default **True**) refuses to ever discard real captured
      audio to satisfy the clock model -- the raw-audio-preservation
      invariant (K6) outranks timeline tidiness. The cursor is allowed to
      run slightly ahead of ``expected``; a later frame's own delta check
      self-corrects it, bounded by ``max_gap_seconds``. Pass ``False``
      explicitly only to reproduce the legacy (unsafe) behaviour, e.g. for a
      fast field rollback or a regression pin proving this fix changes
      something real.
    - ``trace_path``, when given, appends one JSONL line per nonzero
      prepend/drop decision (schema: ts_ms, channel, sequence, start_sample,
      expected, cursor_before, delta, prepend_samples, drop_samples), capped
      at ``trace_max_lines`` so a pathological session cannot fill disk.
      This is WP-C1 Part D: the diagnostic meant to give the next real
      meeting definitive, empirical attribution instead of the synthetic
      reconstruction the 17 Aug investigation had to fall back on. Default
      ``None`` (disabled) -- matches the optional trace contract
      default-off.
    """

    def __init__(
        self, *, sample_rate: int = 16_000, max_gap_seconds: float = 2.0,
        deadband_samples: int = 0, no_drop: bool = True,
        trace_path: str | Path | None = None, trace_max_lines: int = 50_000,
        health_enabled: bool = False, health_window_seconds: float = 20.0,
        health_warn_ratio: float = 0.15,
    ):
        self.sample_rate = sample_rate
        self.max_gap_samples = int(max_gap_seconds * sample_rate)
        self.deadband_samples = max(0, int(deadband_samples))
        self.no_drop = no_drop
        self.origin_100ns: int | None = None
        self.cursors: dict[str, int] = {}
        # Per-source event/sample counters. WP-C2's signal-aware coverage
        # accounting reads these; harmless, additive bookkeeping otherwise.
        self.pad_events: dict[str, int] = {}
        self.drop_events: dict[str, int] = {}
        self.pad_samples_total: dict[str, int] = {}
        self.drop_samples_total: dict[str, int] = {}
        self._trace_path = Path(trace_path) if trace_path is not None else None
        self._trace_max_lines = max(0, int(trace_max_lines))
        self._trace_lines_written = 0
        self._trace_disabled = False
        # WP-C2 (item #2): session-lifetime, per-source signal-aware
        # counters, computed from every frame's own PCM content (not just
        # its sample COUNT) in `_observe_signal` below. Unconditional/
        # always-on, like pad_events/drop_events above: pure O(1)-per-frame
        # bookkeeping with zero effect on align()'s return value or any
        # existing counter, so per this project's own flag-gating
        # convention (see the WP-C2 plan doc's own "no flag needed for the
        # accounting itself" reasoning) it ships without one.
        self.raw_samples_total: dict[str, int] = {}
        self.zero_samples_total: dict[str, int] = {}
        self.zero_run_events: dict[str, int] = {}
        self.zero_run_largest_samples: dict[str, int] = {}
        self.near_silent_chunks_total: dict[str, int] = {}
        self.total_chunks: dict[str, int] = {}
        self._near_silent_dbfs = NEAR_SILENT_DBFS_DEFAULT
        # Experimental capture-health diagnostics require explicit local options.
        self._capture_health_enabled = health_enabled
        self._health_window_sec = health_window_seconds
        self._health_warn_ratio = health_warn_ratio
        self._health_window_samples = max(
            1, int(self._health_window_sec * sample_rate))
        self._health_windows: dict[str, collections.deque] = {}
        self._health_degraded: dict[str, bool] = {}

    def reset(self) -> None:
        self.origin_100ns = None
        self.cursors.clear()
        # WP-C2/WP-C3 (items #2, #3): these are SESSION-scoped -- reset() is
        # called once per new session (protocol_handlers.py's "start"
        # handler) so a long-lived sidecar process never blends one
        # session's signal-coverage/health numbers into the next. (Note:
        # the pre-existing pad_events/drop_events/pad_samples_total/
        # drop_samples_total counters above are NOT cleared here even
        # though every other per-session structure this method touches is
        # -- observed in passing, left unchanged as out of scope for this
        # pass's 3 assigned items.)
        self.raw_samples_total.clear()
        self.zero_samples_total.clear()
        self.zero_run_events.clear()
        self.zero_run_largest_samples.clear()
        self.near_silent_chunks_total.clear()
        self.total_chunks.clear()
        self._health_windows.clear()
        self._health_degraded.clear()

    def rearm_trace(self, trace_path: str | Path | None) -> None:
        """Point future prepend/drop events at a new (or no) trace file.

        The constructor's ``trace_path`` exists for direct/test construction,
        which happens before any session id is known; production wiring
        constructs one long-lived `AudioTimeline` and calls this at each
        session's "start" (WP-C1 Part D), alongside `reset()`, once the
        session directory is known. A no-op replaces the counter and warning
        state along with the path so a prior session's trace being capped at
        `trace_max_lines` never suppresses the next session's trace.
        """
        self._trace_path = Path(trace_path) if trace_path is not None else None
        self._trace_lines_written = 0
        self._trace_disabled = False

    def _observe_signal(self, frame: AudioFrame) -> None:
        """WP-C2/WP-C3 (items #2, #3): accumulate this frame's own signal
        content, independent of which branch below handles its timeline
        position -- both a non-v3/no-timestamp frame and a fully-aligned
        one carry equally real (or equally silent) audio. Best-effort and
        fail-silent BY CONSTRUCTION: the entire body runs under one blanket
        guard, so a diagnostics failure of any kind here can never affect
        the authoritative alignment instruction `align()` returns
        (constraint K3; mirrors `_write_trace`'s own posture in this class,
        widened from "guard the risky part" to "guard the whole method"
        since this one runs on every single frame for the life of a
        session, not just on a rare nonzero decision).
        """
        try:
            source = frame.source
            samples = np.frombuffer(frame.pcm, dtype="<i2")
            if samples.size == 0:
                return
            zero_count, run_events, largest_run = zero_run_stats(samples)
            self.raw_samples_total[source] = (
                self.raw_samples_total.get(source, 0) + int(samples.size))
            if zero_count:
                self.zero_samples_total[source] = (
                    self.zero_samples_total.get(source, 0) + zero_count)
                self.zero_run_events[source] = (
                    self.zero_run_events.get(source, 0) + run_events)
                self.zero_run_largest_samples[source] = max(
                    self.zero_run_largest_samples.get(source, 0), largest_run)
            if frame_dbfs(samples) < self._near_silent_dbfs:
                self.near_silent_chunks_total[source] = (
                    self.near_silent_chunks_total.get(source, 0) + 1)
            self.total_chunks[source] = self.total_chunks.get(source, 0) + 1
            if self._capture_health_enabled:
                self._observe_health(
                    source, sample_count=int(samples.size), zero_count=zero_count)
        except Exception as exc:
            try:
                print(f"[audio_protocol] _observe_signal failed ({exc}) -- "
                      "signal-aware coverage/health accounting skipped for "
                      "this frame only; alignment is unaffected",
                      file=sys.stderr, flush=True)
            except Exception:
                pass

    def _observe_health(
        self, source: str, *, sample_count: int, zero_count: int,
    ) -> None:
        """WP-C3 (item #3): roll `sample_count`/`zero_count` into a
        configured per-source window and print
        one transition line to stderr the first time a channel crosses
        the configured warning ratio and one more when it
        recovers (never repeats while steady) -- the 30-second-visible
        signal MASTER_CHECKLIST_2026-08-06.md item 0b asked for
        ("add a live zero-ratio capture-health check that would have
        caught this in 30 seconds"). Cold-start guarded: never verdicts
        before the window is full, so a session's first few chunks can't
        false-positive. Caller already checked `_capture_health_enabled`.
        """
        window = self._health_windows.setdefault(source, collections.deque())
        window.append((sample_count, zero_count))
        cap = self._health_window_samples
        total = sum(s for s, _ in window)
        while total > cap and len(window) > 1:
            old_samples, _ = window.popleft()
            total -= old_samples
        if total < cap:
            return
        zero_total = sum(z for _, z in window)
        ratio = (zero_total / total) if total else 0.0
        degraded = ratio >= self._health_warn_ratio
        was_degraded = self._health_degraded.get(source, False)
        self._health_degraded[source] = degraded
        if degraded == was_degraded:
            return
        try:
            if degraded:
                print(
                    f"[audio_protocol] capture_health degraded: {ratio:.0%} "
                    f"of the last {self._health_window_sec:.0f}s on "
                    f"{source} is exact digital silence",
                    file=sys.stderr, flush=True,
                )
            else:
                print(
                    f"[audio_protocol] capture_health recovered: {source} "
                    f"zero-ratio back to {ratio:.0%} over the last "
                    f"{self._health_window_sec:.0f}s",
                    file=sys.stderr, flush=True,
                )
        except Exception:
            pass

    def signal_coverage(self, source: str) -> dict[str, Any] | None:
        """WP-C2 (item #2): additive, session-lifetime signal-aware
        coverage for one source -- complements, never replaces, the
        sample-count-only `coverage_ratio` computed elsewhere
        (`protocol_handlers.py`'s `_capture_evidence`). Returns ``None`` if
        this source has not produced any frames yet this session (cold
        start; the existing `coverage_ratio` has the same "no data yet"
        shape via its own ``None`` branch).

        ``signal_coverage_ratio`` is the fraction of arrived samples that
        are NOT exact zero. `coverage_ratio` alone would read ~1.0 ("100%
        of expected audio arrived") on a channel that is 26% digital
        silence (the exact blind spot MASTER_CHECKLIST_2026-08-06.md item
        0a describes: `gap_events: 0, coverage_ratio: 0.999746` on a
        capture that was 26% holes); `signal_coverage_ratio` would read
        ~0.74 on that same channel.
        """
        raw = self.raw_samples_total.get(source, 0)
        if raw <= 0:
            return None
        zero = self.zero_samples_total.get(source, 0)
        chunks = self.total_chunks.get(source, 0) or 1
        return {
            "raw_sample_count": raw,
            "zero_run_sample_count": zero,
            "signal_coverage_ratio": round(1.0 - (zero / raw), 6),
            "zero_run_events": self.zero_run_events.get(source, 0),
            "largest_zero_run_ms": round(
                self.zero_run_largest_samples.get(source, 0)
                * 1000 / self.sample_rate, 3),
            "near_silent_chunk_ratio": round(
                self.near_silent_chunks_total.get(source, 0) / chunks, 4),
        }

    def signal_coverage_snapshot(self) -> dict[str, dict[str, Any]]:
        """`signal_coverage()` for every source that has produced a frame
        this session. Convenience for a caller (e.g.
        `record_capture_end_offsets`'s optional `signal_coverage` kwarg in
        `session_recovery.py`) that wants every channel at once without
        knowing source names ahead of time."""
        result = {}
        for source in self.raw_samples_total:
            coverage = self.signal_coverage(source)
            if coverage is not None:
                result[source] = coverage
        return result

    def capture_health(self, source: str) -> dict[str, Any] | None:
        """WP-C3 (item #3): current rolling-window live capture-health
        verdict for one source. Returns ``None`` when
        capture-health diagnostics are off (default) or the window has
        not filled yet (cold-start guard -- never verdict on a partial
        window). Read-only; does not mutate state or print anything --
        the log-line transition happens once, live, inside
        `_observe_health` as frames arrive; this method is for a future
        poller (HUD/metrics wiring) that wants the CURRENT verdict on
        demand.
        """
        if not self._capture_health_enabled:
            return None
        window = self._health_windows.get(source)
        if not window:
            return None
        total = sum(s for s, _ in window)
        if total < self._health_window_samples:
            return None
        zero_total = sum(z for _, z in window)
        ratio = round(zero_total / total, 4) if total else 0.0
        return {
            "capture_health_window_zero_ratio": ratio,
            "capture_health_degraded": ratio >= self._health_warn_ratio,
            "capture_health_window_sec": self._health_window_sec,
        }

    def align(self, frame: AudioFrame) -> dict[str, Any]:
        self._observe_signal(frame)
        if frame.protocol != VERSION or frame.capture_time is None:
            cursor = self.cursors.get(frame.source, 0)
            self.cursors[frame.source] = cursor + frame.frame_count
            return {"prepend_samples": 0, "drop_samples": 0,
                    "timeline_start_sample": cursor, "discontinuity": False}
        if self.origin_100ns is None:
            self.origin_100ns = frame.capture_time
        expected = capture_timeline_expected_sample(
            frame.capture_time, self.origin_100ns, self.sample_rate,
        )
        cursor = self.cursors.get(frame.source, 0)
        cursor_before = cursor
        delta = expected - cursor
        discontinuity = frame.discontinuity
        if delta > self.max_gap_samples:
            # A device restart/suspend jump is an explicit new epoch. Do not
            # synthesize minutes of silence or let one source explode memory.
            cursor = expected
            delta = 0
            discontinuity = True

        if abs(delta) <= self.deadband_samples:
            # Routine jitter within tolerance: trust the real sample count
            # and touch nothing. This is the primary fix -- see the class
            # docstring's root-cause note.
            prepend = 0
            drop = 0
        elif delta > 0:
            prepend = delta - self.deadband_samples
            drop = 0
        else:
            excess = (-delta) - self.deadband_samples
            if self.no_drop:
                # Never discard real captured audio to satisfy a clock model
                # -- the raw-audio-preservation invariant (K6) outranks
                # timeline tidiness. The cursor is allowed to run slightly
                # ahead of `expected`; a later frame's own delta check
                # self-corrects it, bounded by max_gap_samples.
                prepend = 0
                drop = 0
            else:
                prepend = 0
                drop = min(frame.frame_count, excess)

        start = cursor + prepend
        kept = frame.frame_count - drop
        self.cursors[frame.source] = start + kept
        if prepend:
            self.pad_events[frame.source] = self.pad_events.get(frame.source, 0) + 1
            self.pad_samples_total[frame.source] = (
                self.pad_samples_total.get(frame.source, 0) + prepend)
        if drop:
            self.drop_events[frame.source] = self.drop_events.get(frame.source, 0) + 1
            self.drop_samples_total[frame.source] = (
                self.drop_samples_total.get(frame.source, 0) + drop)
        if prepend or drop:
            self._write_trace(
                frame, expected=expected, cursor_before=cursor_before,
                delta=delta, prepend=prepend, drop=drop,
            )
        return {
            "prepend_samples": prepend,
            "drop_samples": drop,
            "timeline_start_sample": start,
            "discontinuity": discontinuity or bool(prepend or drop),
        }

    def _write_trace(
        self, frame: AudioFrame, *, expected: int, cursor_before: int,
        delta: int, prepend: int, drop: int,
    ) -> None:
        """WP-C1 Part D: append one durable evidence line for a nonzero
        pad/drop decision.

        Best-effort and fail-silent by design -- a broken diagnostic must
        never take down the live capture path (constraint K3). Both the
        line-count cap and a write failure permanently disable further
        writes for this instance after logging exactly one warning.
        """
        if self._trace_path is None or self._trace_disabled:
            return
        if self._trace_lines_written >= self._trace_max_lines:
            self._trace_disabled = True
            print(
                f"[audio_protocol] capture_align_trace reached "
                f"{self._trace_max_lines} lines at {self._trace_path}; "
                "disabling further trace writes for this session",
                file=sys.stderr, flush=True,
            )
            return
        row = {
            "ts_ms": int(time.time() * 1000),
            "channel": frame.source,
            "sequence": frame.sequence,
            "start_sample": frame.start_sample,
            "expected": expected,
            "cursor_before": cursor_before,
            "delta": delta,
            "prepend_samples": prepend,
            "drop_samples": drop,
        }
        try:
            with open(self._trace_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        except OSError as exc:
            self._trace_disabled = True
            print(
                f"[audio_protocol] capture_align_trace write failed for "
                f"{self._trace_path}: {exc}; disabling further trace writes "
                "for this session",
                file=sys.stderr, flush=True,
            )
            return
        self._trace_lines_written += 1
