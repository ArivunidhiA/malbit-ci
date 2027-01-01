"""Bounded live mic/system durability batching, enabled by default.

This module owns only arbitration.  The capture protocol handler remains the
authority for admission, ACK ordering, projection, ASR, and recovery fencing.
An offered intent is never discarded: it is either paired with one exact
opposite-lane intent or submitted through the existing singleton commit API.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import time

import capture_durability
import capture_hwm


PAIR_DEADLINE_SECONDS = 0.008
# Opposite-lane arrival submits immediately.  Consequently the serialized
# arbiter retains at most one unmatched lane head, not two.
MAX_PENDING = 1
_LATENCY_SAMPLE_LIMIT = 2048


class LiveCaptureBatchError(RuntimeError):
    """Base class for fail-closed live batch arbitration errors."""


class LiveCaptureBatchQueueFull(LiveCaptureBatchError):
    """A lane already owns the arbiter's one bounded pending slot."""


class LiveCaptureBatchReceiptMismatch(LiveCaptureBatchError):
    """Storage returned a receipt that does not prove the offered intent."""


@dataclasses.dataclass(slots=True)
class _Pending:
    coordinator: capture_durability.CaptureDurabilityCoordinator
    intent: capture_durability.CaptureFrameIntent
    promise: asyncio.Future
    entered_ns: int
    timer: asyncio.TimerHandle | None = None
    submitted: bool = False


class LiveCaptureBatchArbiter:
    """One event-loop-serialized, one-unmatched-head admission point.

    ``offer`` contains no ``await``.  Therefore lookup, removal, and storage
    submission are one event-loop turn and a deadline/partner/EOS cancellation
    cannot double-submit an entry.  Returned futures are deliberately ordinary
    asyncio futures; callers must shield them, just as the existing handler
    shields the coordinator's non-cancelling storage future.
    """

    def __init__(self, *, pair_deadline_seconds: float = PAIR_DEADLINE_SECONDS):
        deadline = float(pair_deadline_seconds)
        if not 0.0 < deadline <= 0.050:
            raise ValueError("live capture batch deadline must be in (0, 50ms]")
        self._deadline = deadline
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending: dict[str, _Pending] = {}
        self._metrics = {
            "offers": 0,
            "batch_commands": 0,
            "singleton_commands": 0,
            "deadline_fallbacks": 0,
            "mismatch_fallbacks": 0,
            "ineligible_singletons": 0,
            "queue_rejections": 0,
            "storage_failures": 0,
            "receipt_mismatches": 0,
            "receipt_successes": 0,
            "pending_depth_max": 0,
        }
        self._receipt_latency_ms: collections.deque[float] = collections.deque(
            maxlen=_LATENCY_SAMPLE_LIMIT
        )

    def _running_loop(self) -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise LiveCaptureBatchError("live batch arbiter changed event loops")
        return loop

    @staticmethod
    def _pairable(first: _Pending, second: _Pending) -> bool:
        a, b = first.intent, second.intent
        return (
            first.coordinator is second.coordinator
            and a.source != b.source
            and {a.source, b.source} == {"mic", "system"}
            and a.session_id == b.session_id
            and a.recorder_incarnation == b.recorder_incarnation
            and a.helper_wire_sample_end - a.helper_wire_sample_start == 640
            and b.helper_wire_sample_end - b.helper_wire_sample_start == 640
            and a.canonical_sample_end - a.canonical_sample_start == 640
            and b.canonical_sample_end - b.canonical_sample_start == 640
            and len(a.canonical_pcm) == 1280
            and len(b.canonical_pcm) == 1280
        )

    @staticmethod
    def _receipt_matches(intent, receipt, expected_backend) -> bool:
        return (
            type(receipt) is capture_durability.StableCaptureReceipt
            and receipt.session_id == intent.session_id
            and receipt.recorder_incarnation == intent.recorder_incarnation
            and receipt.source == intent.source
            and receipt.stream_epoch == intent.stream_epoch
            and receipt.lease_incarnation == intent.lease_incarnation
            and receipt.sequence == intent.sequence
            and receipt.helper_wire_sample_start == intent.helper_wire_sample_start
            and receipt.helper_wire_sample_end == intent.helper_wire_sample_end
            and receipt.canonical_sample_start == intent.canonical_sample_start
            and receipt.canonical_sample_end == intent.canonical_sample_end
            and receipt.canonical_byte_end == intent.canonical_sample_end * 2
            and isinstance(receipt.canonical_prefix_sha256, str)
            and len(receipt.canonical_prefix_sha256) == 64
            and isinstance(receipt.snapshot_sha256, str)
            and len(receipt.snapshot_sha256) == 64
            and capture_hwm.receipt_contract_valid(
                receipt.durability_profile, receipt.power_loss_contract
            )
            and receipt.authority_backend is expected_backend
        )

    def offer(
        self,
        coordinator: capture_durability.CaptureDurabilityCoordinator,
        intent: capture_durability.CaptureFrameIntent,
        *,
        eligible: bool,
        entered_ns: int | None = None,
    ) -> asyncio.Future:
        """Offer one intent and return its exact-lane stable-receipt future."""

        loop = self._running_loop()
        promise = loop.create_future()
        entry = _Pending(
            coordinator=coordinator,
            intent=intent,
            promise=promise,
            entered_ns=(time.monotonic_ns() if entered_ns is None else int(entered_ns)),
        )
        self._metrics["offers"] += 1
        if not eligible:
            self._metrics["ineligible_singletons"] += 1
            self._submit_single(entry)
            return promise

        source = intent.source
        if source not in ("mic", "system"):
            self._metrics["ineligible_singletons"] += 1
            self._submit_single(entry)
            return promise
        if source in self._pending:
            self._metrics["queue_rejections"] += 1
            promise.set_exception(
                LiveCaptureBatchQueueFull(
                    f"live batch pending slot is occupied for {source}"
                )
            )
            return promise

        opposite = "system" if source == "mic" else "mic"
        partner = self._pending.get(opposite)
        if partner is not None:
            self._pending.pop(opposite)
            if partner.timer is not None:
                partner.timer.cancel()
                partner.timer = None
            if self._pairable(partner, entry):
                self._submit_batch(partner, entry)
                return promise
            self._metrics["mismatch_fallbacks"] += 1
            self._submit_single(partner)

        if len(self._pending) >= MAX_PENDING:
            self._metrics["queue_rejections"] += 1
            promise.set_exception(LiveCaptureBatchQueueFull("live batch queue is full"))
            return promise
        self._pending[source] = entry
        self._metrics["pending_depth_max"] = max(
            self._metrics["pending_depth_max"], len(self._pending)
        )
        entry.timer = loop.call_later(self._deadline, self._expire, source, entry)
        return promise

    def _expire(self, source: str, entry: _Pending) -> None:
        if self._pending.get(source) is not entry:
            return
        self._pending.pop(source)
        entry.timer = None
        self._metrics["deadline_fallbacks"] += 1
        self._submit_single(entry)

    def _submit_single(self, entry: _Pending) -> None:
        if entry.submitted:
            raise LiveCaptureBatchError("live capture entry was submitted twice")
        entry.submitted = True
        self._metrics["singleton_commands"] += 1
        try:
            storage_future = entry.coordinator.commit_frame(entry.intent)
        except BaseException as exc:
            self._finish_failure((entry,), exc)
            return
        self._bridge_storage(storage_future, (entry,))

    def _submit_batch(self, first: _Pending, second: _Pending) -> None:
        if first.submitted or second.submitted:
            raise LiveCaptureBatchError("live capture batch member was submitted twice")
        first.submitted = second.submitted = True
        self._metrics["batch_commands"] += 1
        entries = (first, second)
        try:
            storage_future = first.coordinator.commit_frame_batch(
                (first.intent, second.intent)
            )
        except BaseException as exc:
            self._finish_failure(entries, exc)
            return
        self._bridge_storage(storage_future, entries)

    def _bridge_storage(self, storage_future, entries: tuple[_Pending, ...]) -> None:
        loop = self._loop
        if loop is None:
            raise LiveCaptureBatchError("live batch arbiter has no event loop")

        def completed(done) -> None:
            try:
                result = done.result()
            except BaseException as exc:
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(self._finish_failure, entries, exc)
                return
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._finish_success, entries, result)

        storage_future.add_done_callback(completed)

    def _finish_failure(self, entries: tuple[_Pending, ...], exc: BaseException) -> None:
        self._metrics["storage_failures"] += len(entries)
        for entry in entries:
            if not entry.promise.done():
                entry.promise.set_exception(exc)

    def _finish_success(self, entries: tuple[_Pending, ...], result) -> None:
        receipts = result if type(result) is tuple else (result,)
        by_source = {getattr(receipt, "source", None): receipt for receipt in receipts}
        valid = (
            len(receipts) == len(entries)
            and len(by_source) == len(entries)
            and all(
                self._receipt_matches(
                    entry.intent,
                    by_source.get(entry.intent.source),
                    entry.coordinator.authority_backend,
                )
                for entry in entries
            )
        )
        if valid and len(entries) == 2:
            first, second = (
                by_source[entries[0].intent.source],
                by_source[entries[1].intent.source],
            )
            valid = (
                first.generation == second.generation
                and first.snapshot_sha256 == second.snapshot_sha256
                and first.durability_profile is second.durability_profile
                and first.receipt_mode is second.receipt_mode
                and first.authority_backend is second.authority_backend
            )
        if not valid:
            exc = LiveCaptureBatchReceiptMismatch(
                "storage batch failed exact all-lane receipt read-back"
            )
            self._metrics["receipt_mismatches"] += len(entries)
            for entry in entries:
                if not entry.promise.done():
                    entry.promise.set_exception(exc)
            return
        now_ns = time.monotonic_ns()
        for entry in entries:
            receipt = by_source.get(entry.intent.source)
            self._metrics["receipt_successes"] += 1
            self._receipt_latency_ms.append((now_ns - entry.entered_ns) / 1_000_000.0)
            if not entry.promise.done():
                entry.promise.set_result(receipt)

    def metrics_snapshot(self) -> dict[str, object]:
        """Content-free bounded evidence for live-handler promotion runs."""

        values = tuple(self._receipt_latency_ms)
        return {
            "schema_version": 1,
            "enabled": True,
            **self._metrics,
            "pending_depth": len(self._pending),
            "pair_deadline_ms": self._deadline * 1000.0,
            "receipt_latency_observations": len(values),
            "receipt_latency_ms_max": max(values, default=0.0),
            "receipt_latency_ms": values,
        }
