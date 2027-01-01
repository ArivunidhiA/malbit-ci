"""Wall-clock <-> session-audio-clock mapping (V21, Meeting Plan V2 — see
docs/research/2026-07-14/02-diarization.md §4.5).

Screen-OCR name observations are stamped in wall-clock time; diarization runs on
the session-audio clock. `utterances.jsonl` rows carry BOTH (`wall_ts` +
`audio_start`), giving anchor pairs. The offset (wall - audio) is roughly
constant (= when audio-second-0 happened) plus per-utterance STT/MT latency
jitter, so the robust estimator is the MEDIAN offset. Pure stdlib — testable
without any session.
"""
from __future__ import annotations

import statistics


def parse_wall(ts) -> float | None:
    """'HH:MM:SS' or 'HH:MM:SS.mmm' -> seconds-of-day (float). A numeric value is
    returned as-is (already seconds). None/garbage -> None."""
    if ts is None:
        return None
    if isinstance(ts, (int, float)):
        return float(ts)
    s = str(ts).strip()
    if not s:
        return None
    try:
        parts = s.split(":")
        if len(parts) != 3:
            return float(s)
        h, m = int(parts[0]), int(parts[1])
        sec = float(parts[2])
        return h * 3600 + m * 60 + sec
    except (ValueError, IndexError):
        return None


def build_anchors(rows: list[dict]) -> list[tuple[float, float]]:
    """From utterances.jsonl rows, build [(wall_sod, audio_sec), ...] anchors."""
    anchors = []
    for row in rows:
        w = parse_wall(row.get("wall_ts"))
        a = row.get("audio_start")
        if w is None or a is None:
            continue
        try:
            anchors.append((w, float(a)))
        except (TypeError, ValueError):
            continue
    return anchors


class WallToAudio:
    """Maps a wall-clock time (seconds-of-day) to session-audio seconds using the
    median wall-audio offset. `available` is False when there were no anchors
    (the caller then can't fuse and should no-op)."""

    def __init__(self, anchors: list[tuple[float, float]]):
        offsets = [w - a for (w, a) in anchors]
        self.available = len(offsets) > 0
        self._offset = statistics.median(offsets) if offsets else 0.0
        self._anchors = sorted(anchors)

    @property
    def offset(self) -> float:
        return self._offset

    def map(self, wall) -> float | None:
        """wall (str 'HH:MM:SS' or seconds-of-day) -> session-audio seconds."""
        w = parse_wall(wall)
        if w is None or not self.available:
            return None
        return w - self._offset
