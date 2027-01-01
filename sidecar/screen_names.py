"""Screen-OCR name fusion (V21/V30, Meeting Plan V2 — see
docs/research/2026-07-14/06-capture-screen-ui.md §B3).

A separate Swift helper (`screen-names`, owner-built) reads participant names
from the meeting-app UI and streams `screen_names` observations. This module is
the sidecar side: it accumulates cluster×name co-occurrence over the meeting and
assigns each speaker its most-co-occurring name. Co-occurrence over minutes is
far more robust than per-frame highlight detection (a wrong per-frame read costs
nothing; only a SYSTEMATIC wrong-name would hurt, which hysteresis absorbs).

Pure Python — no capture, no Vision, no models — so it is fully unit-testable
with synthetic observation streams. Names are display overlays; the underlying
"Speaker N" cluster label is never destroyed (reversible). Manual rename always
beats OCR; OCR can never override a manual name.
"""
from __future__ import annotations

import os
import unicodedata

MIN_EVIDENCE = 3.0
MARGIN = 2.0


def sanitize_name(value: object) -> str | None:
    if not isinstance(value, str) or len(value) > 128:
        return None
    if any(unicodedata.category(char).startswith("C") for char in value):
        return None
    return value.strip() or None


class NameFuser:
    """Accumulates evidence M[cluster][name] and resolves cluster -> name with a
    minimum-evidence threshold, a runner-up margin, and hysteresis."""

    def __init__(self, min_evidence: float = MIN_EVIDENCE, margin: float = MARGIN):
        self.min_evidence = float(min_evidence)
        self.margin = float(margin)
        self.reset()

    def reset(self):
        self._evidence: dict[str, dict[str, float]] = {}   # cluster -> {name: weight}
        self._assigned: dict[str, str] = {}                # cluster -> name (current)
        self._manual: set[str] = set()                     # clusters with a manual name

    def observe(self, cluster: str, name: str, weight: float = 1.0):
        """Add co-occurrence evidence that `cluster` is `name`. The caller
        already time-matched the diarized cluster to a screen observation."""
        name = sanitize_name(name)
        if not cluster or name is None:
            return
        m = self._evidence.setdefault(cluster, {})
        m[name] = m.get(name, 0.0) + float(weight)

    def manual_rename(self, cluster: str, name: str):
        """A human named this cluster — supreme precedence; OCR can never override."""
        name = sanitize_name(name)
        if not cluster or name is None:
            return
        self._manual.add(cluster)
        self._assigned[cluster] = name

    def _resolve(self, cluster: str) -> str | None:
        if cluster in self._manual:
            return self._assigned.get(cluster)
        m = self._evidence.get(cluster)
        if not m:
            return None
        ranked = sorted(m.items(), key=lambda kv: -kv[1])
        top_name, top = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        incumbent = self._assigned.get(cluster)

        # Hysteresis: an established incumbent is kept unless the top name is
        # DIFFERENT and clears `margin` x the incumbent's own evidence — a weak
        # or tied challenger never flips a name that already stuck.
        if incumbent is not None:
            if top_name == incumbent:
                return incumbent
            inc_ev = m.get(incumbent, 0.0)
            if top >= self.min_evidence and top >= self.margin * max(inc_ev, 1e-9):
                return top_name
            return incumbent

        # First assignment: require enough evidence AND a clear runner-up margin.
        if top < self.min_evidence or top < self.margin * max(second, 1e-9):
            return None
        return top_name

    def assignments(self) -> dict[str, str]:
        """Return {cluster: name} for every cluster with a confident assignment.
        Also updates the internal incumbent map (so hysteresis is stateful)."""
        out = {}
        clusters = set(self._evidence) | set(self._manual)
        for c in clusters:
            name = self._resolve(c)
            if name is not None:
                self._assigned[c] = name
                out[c] = name
        return out

    def newly_assigned(self, prev: dict[str, str]) -> dict[str, str]:
        """Assignments that changed vs `prev` — for emitting speaker_renamed only
        on real changes."""
        cur = self.assignments()
        return {c: n for c, n in cur.items() if prev.get(c) != n}


def fuse_offline(name_observations: list[dict], segments: list, wall_to_audio,
                 window_sec: float = 1.5) -> dict:
    """V21 offline fusion: given name observations (each {wall_ts, name,
    conf?, active?}) + diarization `segments` [(start, end, cluster_idx), ...] +
    a WallToAudio mapper, vote name -> cluster by temporal overlap and return
    {cluster_label ("Speaker N"): name}. An observation with active=False (name
    merely visible, not the active speaker) is ignored — visibility alone does
    not disambiguate in gallery view."""
    fuser = NameFuser()
    if wall_to_audio is None or not getattr(wall_to_audio, "available", False):
        return {}
    for obs in name_observations:
        name = obs.get("name") or obs.get("active_name")
        if not name:
            continue
        if obs.get("active") is False:
            continue
        t_audio = wall_to_audio.map(obs.get("wall_ts"))
        if t_audio is None:
            continue
        conf = float(obs.get("conf", obs.get("active_confidence", 1.0)) or 1.0)
        for (s, e, idx) in segments:
            if (s - window_sec) <= t_audio <= (e + window_sec):
                fuser.observe(f"Speaker {int(idx) + 1}", name, weight=conf)
    return fuser.assignments()
