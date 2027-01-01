"""Constrained agglomerative clustering for speaker diarization (V16, Meeting
Plan V2 — see docs/research/2026-07-14/02-diarization.md §4.1).

Pure numpy/scipy — no ONNX/model dependency, so fully unit-testable with
synthetic embeddings. Implements what sherpa-onnx's bare `FastClusteringConfig`
lacks and that measurably over-split real far-field multi-speaker audio
(48 clusters for ~7 real speakers, measured 2026-07-13): a minimum cluster-mass
floor (folded by CENTROID similarity, not time), a cannot-link constraint so
temporally-overlapping speech never merges into one speaker, and a hard
speaker-count cap. Complete-linkage AHC (sherpa's algorithm) requires every pair
within a cluster to clear the similarity bar, so one noisy far-field embedding
permanently fragments a real speaker; average-linkage tolerates that noise while
the repair loop below cleans up what's left.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster


def _cancelled(cancel_cb: Callable[[], bool] | None) -> bool:
    return cancel_cb is not None and cancel_cb()


def _normalize(embeddings: np.ndarray) -> np.ndarray:
    return embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9)


def _cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    na = a / (np.linalg.norm(a) + 1e-9)
    nb = b / (np.linalg.norm(b) + 1e-9)
    return 1.0 - float(np.dot(na, nb))


def _renumber_by_first_appearance(labels: np.ndarray) -> np.ndarray:
    order: list = []
    for lab in labels.tolist():
        if lab not in order:
            order.append(lab)
    remap = {lab: i for i, lab in enumerate(order)}
    return np.array([remap[lab] for lab in labels.tolist()], dtype=int)


def _stats(labels: np.ndarray, embeddings: np.ndarray, durations: np.ndarray) -> dict:
    out = {}
    for lab in sorted(set(labels.tolist())):
        idx = np.where(labels == lab)[0]
        out[int(lab)] = {
            "sec": float(durations[idx].sum()),
            "centroid": embeddings[idx].mean(axis=0),
            "n_units": int(len(idx)),
        }
    return out


def _cannot_link_matrix(spans, min_overlap: float = 0.5):
    """(n, n) bool matrix: True where units i, j overlap in TIME by more than
    `min_overlap` seconds — i.e. were simultaneously voiced, so they cannot be
    the same speaker regardless of embedding similarity. None disables the
    constraint entirely (spans not supplied)."""
    if spans is None:
        return None
    starts = np.array([s for s, _ in spans], dtype=float)
    ends = np.array([e for _, e in spans], dtype=float)
    lo = np.maximum(starts[:, None], starts[None, :])
    hi = np.minimum(ends[:, None], ends[None, :])
    mat = (hi - lo) > min_overlap
    np.fill_diagonal(mat, False)
    return mat


def cluster_refine(
    embeddings: np.ndarray,
    *,
    durations: np.ndarray | None = None,
    spans: list[tuple[float, float]] | None = None,
    cut_dist: float = 0.55,
    min_cluster_sec: float = 15.0,
    min_cluster_pct: float = 1.0,
    max_speakers: int = 12,
    min_speakers: int = 1,
    num_speakers: int | None = None,
    count_hint: int | None = None,
    cancel_cb: Callable[[], bool] | None = None,
    adaptive_floor: bool = False,
    floor_min_sec: float = 3.0,
) -> tuple[np.ndarray, dict]:
    """Cluster embeddings into speaker labels with the mass-floor/cannot-link/cap
    repair loop.

    embeddings: (N, D) float array, one row per "unit" (a segment or a run of
        temporally-adjacent same-provisional-label segments already merged by
        the caller — see diarize.py's `_unitize`).
    durations: (N,) seconds each unit represents for the mass floor. Defaults
        to 1.0 per unit (every unit counts equally) when not given.
    spans: [(start, end), ...] per unit for the cannot-link constraint. None
        disables cannot-link (never blocks a merge).
    num_speakers: when given (>0), cuts at exactly this many clusters
        (`criterion="maxclust"`) and SKIPS the mass-floor/cap repair — the
        caller pinned a known head count deliberately, so trust it outright
        (this mirrors sherpa's existing `num_clusters>0` behavior). Also
        skips `adaptive_floor`/`floor_min_sec` entirely, for the same reason.
    cancel_cb: R0.003c — polled once per repair-loop iteration (never mid-
        vectorized-op). Unlike the sherpa-onnx embedding pass this runs after,
        this loop is pure Python/numpy with real iteration boundaries, so it
        CAN cooperate with preemption instead of just documenting that it
        can't. A cancellation mid-repair returns the labels as refined SO
        FAR — always a valid clustering, just possibly short of the mass-
        floor/cap targets — never a corrupted or partial-write state.
    adaptive_floor: WP-D4b (item 17c/62b, 2026-08-17 plan) — when True, the
        mass floor (see `_floor_seconds`) scales down toward `floor_min_sec`
        for a short session instead of using the fixed
        `max(min_cluster_sec, min_cluster_pct-of-session)` shipped formula,
        which alone erases a quiet participant in any meeting under ~25 min.
        Default False is BYTE-IDENTICAL to that shipped formula.
    floor_min_sec: the adaptive floor's absolute lower bound (only consulted
        when `adaptive_floor=True`) — below this a "cluster" is noise, not a
        quiet participant with a couple of short turns.
    count_hint: WP-D5 (item 62c, 2026-08-17 plan) — an oracle-free speaker-
        COUNT ESTIMATE (from spectral_count.estimate_num_speakers), used
        ONLY when `num_speakers` is not pinned (None is default and the
        shipped baseline). UNLIKE `num_speakers` (a trusted, user-supplied
        EXACT head count that skips the repair loop entirely), `count_hint`
        is a fallible estimate: it only swaps the initial dendrogram cut
        from `cut_dist`-based to maxclust-at-`count_hint`, and the result
        still runs through the EXACT SAME cannot-link/min_speakers/mass-
        floor/cap repair pipeline as the default cut_dist path — an over-
        or under-estimate still gets corrected by the floor and cap the way
        a bad `cut_dist` would, instead of being trusted outright. Ignored
        whenever `num_speakers` is also given (the explicit pin always wins
        outright, per the existing contract above).

    Returns (labels, stats): labels is (N,) int array renumbered by first
    appearance (0-indexed); stats is
    {label: {"sec": float, "centroid": np.ndarray, "n_units": int}}.
    Empty input returns (empty array, {}).
    """
    n = 0 if embeddings is None else embeddings.shape[0]
    if n == 0:
        return np.array([], dtype=int), {}

    if durations is None:
        durations = np.ones(n, dtype=float)
    durations = np.asarray(durations, dtype=float)

    if n == 1:
        labels = np.array([0], dtype=int)
        return labels, _stats(labels, embeddings, durations)

    norm = _normalize(embeddings)
    Z = linkage(norm, method="average", metric="cosine")
    overlap_mat = _cannot_link_matrix(spans)

    if num_speakers and num_speakers > 0:
        k = min(num_speakers, n)
        labels = fcluster(Z, t=k, criterion="maxclust") - 1
        labels = _split_cannot_link_violations(labels, overlap_mat, cancel_cb)
        labels = _renumber_by_first_appearance(labels)
        return labels, _stats(labels, embeddings, durations)

    if count_hint and count_hint > 0:
        # WP-D5: cut the dendrogram at the estimated k instead of at
        # cut_dist — everything below (cannot-link split, min_speakers
        # floor, mass-floor/cap repair) is IDENTICAL either way, so a bad
        # estimate is corrected by the same machinery that would correct a
        # bad cut_dist.
        k = min(count_hint, n)
        labels = fcluster(Z, t=k, criterion="maxclust") - 1
    else:
        labels = fcluster(Z, t=cut_dist, criterion="distance") - 1
    # Enforce cannot-link immediately: average-linkage (unlike sherpa's
    # complete-linkage) can cut two temporally-overlapping units into the SAME
    # cluster if their embeddings happen to be close (e.g. noisy cross-talk
    # audio). The repair loop below only ever MERGES clusters, so a violation
    # introduced at cut time would otherwise never be corrected.
    labels = _split_cannot_link_violations(labels, overlap_mat, cancel_cb)

    if min_speakers > 1 and len(set(labels.tolist())) < min_speakers:
        k = min(min_speakers, n)
        labels = fcluster(Z, t=k, criterion="maxclust") - 1
        labels = _split_cannot_link_violations(labels, overlap_mat, cancel_cb)

    labels = _repair(
        labels, embeddings, durations, overlap_mat,
        min_cluster_sec=min_cluster_sec, min_cluster_pct=min_cluster_pct,
        max_speakers=max_speakers, min_speakers=min_speakers,
        cancel_cb=cancel_cb,
        adaptive_floor=adaptive_floor, floor_min_sec=floor_min_sec,
    )
    labels = _renumber_by_first_appearance(labels)
    return labels, _stats(labels, embeddings, durations)


def _split_cannot_link_violations(
    labels: np.ndarray, overlap_mat, cancel_cb: Callable[[], bool] | None = None,
) -> np.ndarray:
    """Ensure no two cannot-linked (temporally overlapping) units share a
    label. Peels violating units off into fresh cluster ids until every
    cluster is internally overlap-free. Bounded: at most one split per
    violating unit, so this always terminates."""
    if overlap_mat is None or len(labels) == 0:
        return labels
    labels = labels.copy()
    next_id = int(labels.max()) + 1
    guard = 0
    while guard < 10000:
        guard += 1
        if _cancelled(cancel_cb):
            break
        violation_found = False
        for lab in np.unique(labels):
            idx = np.where(labels == lab)[0]
            if len(idx) < 2:
                continue
            sub = overlap_mat[np.ix_(idx, idx)]
            if not sub.any():
                continue
            # Peel the last unit involved in any violation into its own cluster,
            # then re-scan (the remaining members of `lab` may now be clean).
            violators = np.where(sub.any(axis=1))[0]
            labels[idx[violators[-1]]] = next_id
            next_id += 1
            violation_found = True
            break
        if not violation_found:
            break
    return labels


def _floor_seconds(total_sec: float, *, min_cluster_sec: float, min_cluster_pct: float,
                    adaptive_floor: bool = False, floor_min_sec: float = 3.0) -> float:
    """The mass-floor threshold (seconds): a cluster with less total speech
    than this is folded into its nearest centroid (see `_repair`).

    Shipped/default (`adaptive_floor=False`) formula, BYTE-IDENTICAL to prior
    behavior: `max(min_cluster_sec, min_cluster_pct% of total_sec)` — the
    absolute `min_cluster_sec` term alone dominates any session with less
    than `min_cluster_sec / (min_cluster_pct/100)` seconds of total speech
    mass (~25 min at the shipped 15.0s/1.0%), which erases a quiet
    participant in a shorter meeting (item 17c — the documented short-meeting
    bug).

    WP-D4b adaptive formula (item 17c/62b, 2026-08-17 plan;
    `adaptive_floor=True`): `min(min_cluster_sec, max(floor_min_sec,
    min_cluster_pct% of total_sec))` instead scales the floor DOWN toward
    `floor_min_sec` as the session gets shorter, while still capping it at
    `min_cluster_sec` for long ones — pyannote's min-of-configured-and-
    fraction shape (`clustering.py:361-363` in the untrusted reference clone
    — the SHAPE was reimplemented from the pattern, no code taken),
    translated from embedding-count to our duration-mass domain. At
    `min_cluster_pct=0.55` (the paired default when this flag is on), 0.55%
    of a ~45-minute session's speech mass lands back within a second of the
    original hand-tuned 15.0s absolute value — no regression at the session
    that constant was tuned on, only new (lower) floors for shorter ones.
    """
    if adaptive_floor:
        return min(min_cluster_sec,
                   max(floor_min_sec, min_cluster_pct / 100.0 * total_sec))
    return max(min_cluster_sec, min_cluster_pct / 100.0 * total_sec)


def _repair(labels, embeddings, durations, overlap_mat, *, min_cluster_sec,
            min_cluster_pct, max_speakers, min_speakers,
            cancel_cb: Callable[[], bool] | None = None,
            adaptive_floor: bool = False, floor_min_sec: float = 3.0) -> np.ndarray:
    labels = labels.copy()

    def blocked(a, b) -> bool:
        if overlap_mat is None:
            return False
        ia = np.where(labels == a)[0]
        ib = np.where(labels == b)[0]
        return bool(overlap_mat[np.ix_(ia, ib)].any())

    # --- (a)+(b): mass floor, merging by CENTROID similarity, respecting
    # cannot-link. `exempt` holds clusters that have no legal merge target
    # this pass (e.g. every candidate is cannot-linked) so the loop always
    # terminates instead of retrying the same impossible merge forever.
    total_sec = float(durations.sum())
    floor = _floor_seconds(total_sec, min_cluster_sec=min_cluster_sec,
                           min_cluster_pct=min_cluster_pct,
                           adaptive_floor=adaptive_floor, floor_min_sec=floor_min_sec)
    exempt: set = set()
    guard = 0
    while guard < 10000:
        guard += 1
        if _cancelled(cancel_cb):
            break
        uniq = np.unique(labels)
        if len(uniq) <= max(1, min_speakers):
            break
        mass = {lab: float(durations[labels == lab].sum()) for lab in uniq}
        under = {lab: m for lab, m in mass.items() if m < floor and lab not in exempt}
        if not under:
            break
        victim = min(under, key=lambda k: under[k])
        cents = {lab: embeddings[labels == lab].mean(axis=0) for lab in uniq}
        candidates = [
            (lab, _cosine_dist(cents[victim], cents[lab]))
            for lab in uniq if lab != victim and not blocked(victim, lab)
        ]
        if not candidates:
            exempt.add(victim)
            continue
        target = min(candidates, key=lambda t: t[1])[0]
        labels[labels == victim] = target
        exempt.discard(target)

    # --- (d): cap — merge the closest centroid pair not cannot-linked until
    # <= max_speakers. `min_speakers` floors how far this can shrink further
    # (the mass floor above already respects it; the cap only ever merges).
    guard = 0
    while len(np.unique(labels)) > max_speakers and guard < 10000:
        guard += 1
        if _cancelled(cancel_cb):
            break
        uniq = np.unique(labels)
        cents = {lab: embeddings[labels == lab].mean(axis=0) for lab in uniq}
        best_pair, best_d = None, float("inf")
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                a, b = uniq[i], uniq[j]
                if blocked(a, b):
                    continue
                d = _cosine_dist(cents[a], cents[b])
                if d < best_d:
                    best_d, best_pair = d, (a, b)
        if best_pair is None:
            break  # every remaining pair is cannot-linked; honestly over cap
        a, b = best_pair
        labels[labels == b] = a

    return labels
