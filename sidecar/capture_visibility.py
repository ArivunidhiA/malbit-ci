"""P1.010 — no invisible capture, including in control-failure states.

Acceptance is "no invisible capture observed in declared control-failure
states", which is a privacy property, not a UI nicety. The failure it forbids
is concrete and entirely reachable in this architecture: the sidecar keeps
recording while the HUD shows stopped, or shows nothing at all because every
client disconnected. Someone in the room believes the meeting is not being
recorded, and it is.

macOS gives an orange indicator whenever the microphone is live, and that is a
real backstop — but it says nothing about the SYSTEM audio channel (an online
meeting's remote participants), and it cannot express "this app thinks it is
recording session X". So the app owes its own guarantee.

The rule implemented here: capture may continue only while at least one client
can observe it. If the last observer goes away, capture is not allowed to
quietly keep running. `evaluate` returns the decision; the caller enforces it.
This composes with `_schedule_orphan_watchdog` (which handles the opposite
failure — capture helpers vanishing while the session stays alive).

Deliberately a pure function over a small state record so the invariant can be
tested exhaustively rather than inferred from integration behavior.
"""
from __future__ import annotations

from dataclasses import dataclass

# Declared control-failure states, named so the checklist item's language maps
# onto code. Each is a way the user can lose control of, or sight of, an
# in-progress capture.
CONTROL_FAILURE_STATES = (
    "no_observer",        # every client disconnected
    "ui_desynchronized",  # clients connected but were told a different state
    "indicator_absent",   # the platform indicator is not showing for a live mic
)


@dataclass(frozen=True)
class CaptureVisibility:
    capturing: bool
    """Whether audio is actually being written right now."""

    observer_count: int
    """Clients currently connected and able to render recording state."""

    announced_recording: bool
    """What those clients were last told."""

    mic_active: bool = False
    """Whether the microphone specifically is live (drives the OS indicator)."""

    platform_indicator_visible: bool | None = None
    """The OS mic indicator, when the platform can report it.

    `None` means "not observable here", which is NOT the same as False and
    must never be treated as a violation -- claiming a violation we cannot
    actually see would train whoever reads these reports to ignore them.
    """


@dataclass(frozen=True)
class VisibilityVerdict:
    invisible_capture: bool
    failures: tuple[str, ...]
    must_stop_capture: bool
    reason: str | None = None


def evaluate(state: CaptureVisibility) -> VisibilityVerdict:
    """Decide whether capture is currently observable, and what to do.

    Fails toward stopping: any state where audio is being written and the user
    cannot see that resolves to `must_stop_capture`. Losing the tail of a
    recording is recoverable; recording someone who believes they are not
    being recorded is not.
    """
    failures: list[str] = []

    if state.capturing and state.observer_count <= 0:
        failures.append("no_observer")

    if state.capturing and state.observer_count > 0 and not state.announced_recording:
        # Clients are connected but were last told we are NOT recording. This
        # is the most dangerous case: the HUD is actively displaying a lie.
        failures.append("ui_desynchronized")

    if (state.capturing and state.mic_active
            and state.platform_indicator_visible is False):
        failures.append("indicator_absent")

    invisible = bool(failures)
    return VisibilityVerdict(
        invisible_capture=invisible,
        failures=tuple(failures),
        must_stop_capture=invisible,
        reason=(
            "capture is running but cannot be observed: "
            + ", ".join(failures)
        ) if invisible else None,
    )


def is_visible(state: CaptureVisibility) -> bool:
    return not evaluate(state).invisible_capture
