"""Incremental speaker-label refinement (V19, Meeting Plan V2 — see
docs/research/2026-07-14/02-diarization.md §4.3).

The live greedy tracker (speaker.py) commits one label per utterance and cannot
revisit an early wrong guess. This refiner periodically re-clusters ALL of the
session's utterance embeddings so far (the same constrained AHC the offline pass
uses, sidecar/cluster_refine.py) and emits corrected labels while the meeting is
still happening — so a speaker mislabeled in their first utterance gets fixed a
few utterances later instead of only after Stop.

Pure numpy + cluster_refine — fully unit-testable with synthetic embeddings, no
ONNX. The Pipeline owns one SpeakerRefiner per session (behind
MALBIT_SPEAKER_REFINE, default off), feeds it each utterance's embedding at EOS,
and broadcasts a `speaker_update` (final=false) whenever refine() returns changes.
"""
from __future__ import annotations

import threading

import numpy as np

import cluster_refine


def _overlapping_entries(entries):
    """Indices with positive-time overlap; zero/unknown spans are ignored."""
    ordered = sorted((e["span"][0], e["span"][1], i)
                     for i, e in enumerate(entries)
                     if e["span"][1] > e["span"][0])
    masked = set()
    furthest_end, furthest_idx = float("-inf"), None
    for start, end, idx in ordered:
        if start < furthest_end:
            masked.update((idx, furthest_idx))
        if end > furthest_end:
            furthest_end, furthest_idx = end, idx
    return masked


def _renumber_stable(assignments: dict, prev_labels: dict) -> dict:
    """Map raw cluster indices -> stable "Speaker N" display labels, preferring
    the label the majority of a cluster's members had in the PREVIOUS refine so
    labels don't flap between refines. Brand-new clusters take the next unused
    "Speaker N". `assignments` is {uid: cluster_idx}; returns {uid: "Speaker N"}."""
    # Group uids by their new cluster index.
    clusters: dict[int, list] = {}
    for uid, idx in assignments.items():
        clusters.setdefault(idx, []).append(uid)

    # For each new cluster, vote on the previous label of its members.
    used = set()
    cluster_to_label: dict[int, str] = {}
    # Deterministic order: by first-appearance of the cluster across sorted uids.
    order = []
    for uid in sorted(assignments):
        idx = assignments[uid]
        if idx not in order:
            order.append(idx)

    def _next_free_label() -> str:
        n = 1
        while f"Speaker {n}" in used:
            n += 1
        return f"Speaker {n}"

    for idx in order:
        members = clusters[idx]
        votes: dict[str, int] = {}
        for uid in members:
            prev = prev_labels.get(uid)
            if prev is not None:
                votes[prev] = votes.get(prev, 0) + 1
        chosen = None
        # Prefer the highest-voted prior label that isn't already taken by
        # another new cluster this round.
        for lab, _ in sorted(votes.items(), key=lambda kv: (-kv[1], kv[0])):
            if lab not in used:
                chosen = lab
                break
        if chosen is None:
            chosen = _next_free_label()
        used.add(chosen)
        cluster_to_label[idx] = chosen

    return {uid: cluster_to_label[idx] for uid, idx in assignments.items()}


class SpeakerRefiner:
    """Accumulates per-utterance embeddings and re-clusters them on a cadence."""

    def __init__(self, *, cadence_sec: float = 30.0, cadence_utts: int = 10,
                 min_voiced_sec: float = 1.5, cluster_kwargs: dict | None = None):
        self.cadence_sec = float(cadence_sec)
        self.cadence_utts = int(cadence_utts)
        self.min_voiced_sec = float(min_voiced_sec)
        self.cluster_kwargs = cluster_kwargs or {}
        # R-15 (QA audit 2026-08-08 N-10): one SpeakerRefiner is shared by both
        # capture pipelines (main.py routes a secondary channel's embeddings to
        # the primary's refiner), and its two entry points run on DIFFERENT
        # threads: `add()` from the event loop, `refine()` from an
        # `asyncio.to_thread` worker. `refine()` iterates and re-stacks
        # `_entries` while `add()` appends to it, and both read/write `_labels`
        # and the cadence counters. Reentrant so refine() can call the private
        # helpers without deadlocking.
        self._lock = threading.RLock()
        self.reset()

    def reset(self):
        with self._lock:
            self._generation = getattr(self, "_generation", 0) + 1
            self._entries: list[dict] = []          # {uid, emb, voiced_sec, span}
            self._adds_since_refine = 0
            self._last_refine_t = 0.0
            self._labels: dict[int, str] = {}        # uid -> last emitted label
            self.speaker_count = 0

    def add(self, uid, emb, voiced_sec: float, audio_start: float = 0.0,
            audio_end: float = 0.0):
        """Stash one utterance. `emb` may be None (no embedding) — such entries
        are kept for ordering but never clustered."""
        entry = {
            "uid": uid,
            "emb": None if emb is None else np.array(emb, dtype=np.float32, copy=True),
            "voiced_sec": float(voiced_sec),
            "span": (float(audio_start), float(audio_end)),
        }
        with self._lock:
            self._entries.append(entry)
            self._adds_since_refine += 1

    def due(self, now: float) -> bool:
        with self._lock:
            if not self._entries:
                return False
            if self._adds_since_refine >= self.cadence_utts:
                return True
            return (now - self._last_refine_t) >= self.cadence_sec

    def refine(self, now: float | None = None, *, cancel_cb=None) -> dict:
        """Re-cluster the eligible embeddings and return {uid: "Speaker N"} for
        uids whose label CHANGED since the last refine (empty dict if none).
        Sets self.speaker_count. Resets the cadence counters.

        cancel_cb: R0.003c, threaded straight through to cluster_refine's own
        repair-loop polling — see that function's docstring for the
        graceful-degradation contract (a cancellation returns the labels as
        refined so far, never a corrupted state)."""
        with self._lock:
            self._adds_since_refine = 0
            if now is not None:
                self._last_refine_t = now
            # Snapshot under the lock: the AHC below is real CPU work and
            # `add()` keeps arriving on the event loop while it runs. Clustering
            # a snapshot means a concurrent add is simply picked up by the NEXT
            # refine, instead of mutating the list mid-iteration.
            # Use all cached spans, including low-voiced/no-embedding
            # entries, as evidence of possible simultaneous speech. The sweep
            # avoids quadratic Python work while holding the add/reset lock.
            overlapping = _overlapping_entries(self._entries)
            eligible = [e for i, e in enumerate(self._entries)
                        if e["emb"] is not None
                        and e["voiced_sec"] >= self.min_voiced_sec
                        and i not in overlapping]
            if len(eligible) < 2:
                # Not enough to cluster — everyone is Speaker 1 (or unchanged).
                self.speaker_count = 1 if eligible else 0
                return {}
            prev_labels = dict(self._labels)
            generation = self._generation

        embeddings = np.stack([e["emb"] for e in eligible]).astype(np.float32)
        durations = np.array([e["voiced_sec"] for e in eligible], dtype=float)
        spans = [e["span"] for e in eligible]
        labels, stats = cluster_refine.cluster_refine(
            embeddings, durations=durations, spans=spans, cancel_cb=cancel_cb,
            **self.cluster_kwargs)

        assignments = {eligible[i]["uid"]: int(labels[i]) for i in range(len(eligible))}
        display = _renumber_stable(assignments, prev_labels)
        with self._lock:
            if generation != self._generation:
                return {}
            self.speaker_count = len({display[u] for u in display})
            changed = {uid: lab for uid, lab in display.items()
                       if self._labels.get(uid) != lab}
            self._labels.update(display)
        return changed
