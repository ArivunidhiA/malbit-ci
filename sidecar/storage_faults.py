"""D0.012a — a reusable, deterministic fault-injection harness for the
durable-storage layer.

The acceptance wording is "every declared append/fsync/rename/commit point
addressable". That is a statement about coverage, not about having *a* way to
break a write, so this module is built around a REGISTRY rather than around
`monkeypatch`:

* every durable-storage module declares its commit points at import time via
  `register_point()`, and calls `checkpoint()` at exactly those points;
* `registered_points()` therefore enumerates the complete, machine-readable
  set of places a crash can land, so `D0.012c`'s campaign can iterate it and
  prove there is no point it cannot address (rather than a human remembering
  to add a test when a new fsync appears);
* `checkpoint()` refuses an unregistered name, so a call site added without a
  declaration fails loudly in tests instead of silently escaping the campaign.

Two deliberate choices worth stating:

**Arming is Python-API-only.** There is no `MALBIT_*` env var here, matching
the existing convention in `session_recovery.py`'s `_transition_fault_injector`
("intentionally not configurable through the environment, so production cannot
accidentally enable it"). A storage layer holding irreplaceable meeting audio
must not have a way for a stray environment variable to start corrupting
writes.

**`SimulatedCrash` derives from `BaseException`.** A real `SIGKILL` is not
catchable, and the storage paths here are full of `except Exception` handlers
whose whole job is to degrade gracefully. If the crash injector raised an
`Exception`, those handlers would swallow it and the test would measure the
error path rather than the crash path. Deriving from `BaseException` makes an
injected crash behave like the process death it is modelling.

Cost when disarmed is one module-global boolean read, so production call sites
pay effectively nothing.
"""
from __future__ import annotations

import errno
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field

# Every action the harness can inject. Named after the real failure they
# model, not after the exception class, because the campaign report is read by
# a human deciding whether the behaviour was truthful.
FAULT_ACTIONS = (
    "crash",          # process death mid-operation (uncatchable)
    "enospc",         # disk full
    "eacces",         # permission revoked / sandbox denial
    "eio",            # media error
    "partial_write",  # short write: the bytes are truncated, no error raised
)


class SimulatedCrash(BaseException):
    """Injected process death. Deliberately NOT an `Exception` — see module
    docstring. Nothing in production may catch this."""


class FaultInjectionError(RuntimeError):
    """Misuse of the harness itself (unknown point, unknown action)."""


_LOCK = threading.RLock()
_POINTS: set[str] = set()
# Points that route a raw byte write through `write_budget()`. Recorded in the
# registry rather than in the campaign, so a new writing call site is
# automatically covered by short-write injection instead of waiting for
# somebody to remember to add it to a test's hardcoded list.
_BYTE_POINTS: set[str] = set()
# Read on every checkpoint; kept as a plain module global so the disarmed
# path is a single attribute lookup and a truth test.
_ARMED = False
_PLANS: list["FaultPlan"] = []


@dataclass
class FaultPlan:
    """One armed fault: what to do, where, and how many times.

    `remaining` counts DOWN, so `times=1` models the overwhelmingly common
    case (the first append after some state is reached dies) without the test
    having to disarm the plan itself. `hits` counts UP and is what a test
    asserts on to prove the point was actually reached — a campaign that
    silently never triggers is worse than no campaign.
    """

    point: str
    action: str
    times: int = 1
    # For `partial_write`: how many bytes of the requested write survive.
    keep_bytes: int = 0
    remaining: int = field(init=False)
    hits: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if self.action not in FAULT_ACTIONS:
            raise FaultInjectionError(f"unknown fault action: {self.action!r}")
        if self.point not in _POINTS:
            raise FaultInjectionError(
                f"unknown fault point: {self.point!r} — "
                f"register it with storage_faults.register_point()"
            )
        if self.action == "partial_write" and self.point not in _BYTE_POINTS:
            raise FaultInjectionError(
                f"{self.point!r} does not write bytes; partial_write is only "
                f"meaningful at a point registered with byte_point=True")
        self.remaining = max(0, int(self.times))

    @property
    def spent(self) -> bool:
        return self.remaining <= 0


def register_point(name: str, *, byte_point: bool = False) -> str:
    """Declare a commit point. Returns the name so call sites can do
    `_P_APPEND = register_point("journal.append")` and keep the constant and
    the declaration in one place.

    `byte_point=True` additionally declares that this site routes its write
    length through `write_budget()`, making short-write injection meaningful
    there.
    """
    if not name or not isinstance(name, str):
        raise FaultInjectionError("fault point name must be a non-empty string")
    with _LOCK:
        _POINTS.add(name)
        if byte_point:
            _BYTE_POINTS.add(name)
    return name


def registered_points() -> tuple[str, ...]:
    """Every declared commit point, sorted. This is the campaign's work list."""
    with _LOCK:
        return tuple(sorted(_POINTS))


def byte_points() -> tuple[str, ...]:
    """The subset that can be short-written."""
    with _LOCK:
        return tuple(sorted(_BYTE_POINTS))


def actions_for(point: str) -> tuple[str, ...]:
    """Every fault action that is meaningful at `point`. The campaign iterates
    this so it cannot silently skip a case."""
    with _LOCK:
        if point in _BYTE_POINTS:
            return FAULT_ACTIONS
        return tuple(a for a in FAULT_ACTIONS if a != "partial_write")


def _match(name: str, *, partial: bool) -> FaultPlan | None:
    """Find an armed plan for `name`.

    A byte-writing point calls BOTH `checkpoint()` and `write_budget()`, so the
    two must not steal each other's plans: `partial_write` belongs to
    `write_budget` alone, every other action to `checkpoint` alone.
    """
    for plan in _PLANS:
        if plan.point != name or plan.spent:
            continue
        if (plan.action == "partial_write") != partial:
            continue
        return plan
    return None


def checkpoint(name: str) -> None:
    """Production call site. Raises whatever the armed plan says, else no-op.

    Placed IMMEDIATELY BEFORE the durable operation it names, so "crash at
    `journal.fsync`" means "the bytes reached the page cache but the fsync
    never happened", which is the interesting case.
    """
    if not _ARMED:
        return
    with _LOCK:
        if name not in _POINTS:
            raise FaultInjectionError(f"undeclared fault point: {name!r}")
        plan = _match(name, partial=False)
        if plan is None:
            return
        plan.remaining -= 1
        plan.hits += 1
        action = plan.action
    if action == "crash":
        raise SimulatedCrash(f"injected process death at {name}")
    if action == "enospc":
        raise OSError(errno.ENOSPC, "No space left on device (injected)", name)
    if action == "eacces":
        raise PermissionError(errno.EACCES, "Permission denied (injected)", name)
    if action == "eio":
        raise OSError(errno.EIO, "Input/output error (injected)", name)
    raise FaultInjectionError(       # pragma: no cover - unreachable by _match
        f"unhandled fault action {action!r} at {name!r}")


def write_budget(name: str, requested: int) -> int:
    """How many of `requested` bytes a byte-writing point is allowed to write.

    Short writes are the failure mode that append-only logs are actually most
    vulnerable to (the record lands without its terminator and the NEXT record
    fuses onto it), and they raise no error, so they cannot be modelled by
    `checkpoint()`. Every raw write in this layer routes its length through
    here.
    """
    if not _ARMED:
        return requested
    with _LOCK:
        if name not in _POINTS:
            raise FaultInjectionError(f"undeclared fault point: {name!r}")
        plan = _match(name, partial=True)
        if plan is None:
            return requested
        plan.remaining -= 1
        plan.hits += 1
        return max(0, min(int(plan.keep_bytes), requested))


@contextmanager
def inject(point: str, action: str, *, times: int = 1, keep_bytes: int = 0):
    """Arm one fault for the duration of the block, then always disarm.

    Yields the `FaultPlan` so a test can assert `plan.hits` — proving the
    point was genuinely reached rather than the test passing because nothing
    happened.
    """
    global _ARMED
    plan = FaultPlan(point=point, action=action, times=times,
                     keep_bytes=keep_bytes)
    with _LOCK:
        _PLANS.append(plan)
        _ARMED = True
    try:
        yield plan
    finally:
        with _LOCK:
            try:
                _PLANS.remove(plan)
            except ValueError:      # pragma: no cover - defensive
                pass
            _ARMED = bool(_PLANS)


def disarm_all() -> None:
    """Emergency reset for a test that died holding a plan."""
    global _ARMED
    with _LOCK:
        _PLANS.clear()
        _ARMED = False
