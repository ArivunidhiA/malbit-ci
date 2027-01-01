"""Oracle-free speaker-count estimation via row-pruned spectral eigengap
(WP-D5, item 62c, docs/plans/2026-08-17/04-diarization.md — Stage 3).

Pure numpy/scipy — no ONNX/model dependency, so fully unit-testable with
synthetic embeddings, same posture as cluster_refine.py: the ALGORITHM
PATTERN (row-relative rank pruning -> symmetrize -> unnormalized Laplacian
-> eigengap argmax) is reimplemented from the published spectral-clustering-
for-diarization literature (SpeechBrain's `p_pruning`/`getEigenGaps` design,
cited by the plan), not copied from any vendored/untrusted clone.

Row-relative (rank-based) pruning is deliberately channel-shift INVARIANT: a
session-wide additive shift in embedding space (the measured ~61%
shared-channel-direction finding, docs/plans/2026-08-17/04-diarization.md
§WP-D7) moves every row's absolute cosine values together but leaves each
row's RELATIVE ranking of its neighbors largely unchanged, which is what the
invariance test below exercises — an ABSOLUTE cosine cutoff would need
retuning per channel condition; a per-row RANK cutoff does not.

Consumed by cluster_refine.py (via diarize.py's MALBIT_DIARIZE_COUNT=eigengap
env dispatch) as a count HINT, not a pin: unlike MALBIT_DIARIZE_SPEAKERS
(trusted verbatim, skips the mass-floor/cap repair loop entirely), this
module's estimate still goes through that repair loop afterward, so a bad
estimate degrades gracefully instead of corrupting the output.
"""
from __future__ import annotations

import numpy as np


def _row_pruned_affinity(cos_affinity: np.ndarray, pval: float) -> np.ndarray:
    """Zero out, independently PER ROW, every entry below that row's
    (1 - pval) quantile among its off-diagonal values — keeps roughly the
    top `pval` fraction of each row's nearest neighbors (SpeechBrain's
    p_pruning pattern: "top-(1-pval) rank pruning" per the plan). The
    diagonal (self-similarity, always ~1.0) is excluded from the quantile
    computation so it never distorts a small row's threshold, then zeroed
    unconditionally afterward — a self-loop adds nothing to a Laplacian's
    off-diagonal (inter-point) structure.
    """
    n = cos_affinity.shape[0]
    pruned = np.zeros_like(cos_affinity)
    off_diag = ~np.eye(n, dtype=bool)
    for i in range(n):
        row = cos_affinity[i]
        others = row[off_diag[i]]
        if others.size == 0:
            continue
        # At least one neighbor always survives (ceil, min 1): a degenerate
        # (very small pval, few rows) request must never prune a row to
        # all-zero, which would strand that point as an artificial singleton
        # component regardless of how similar it actually is to its peers.
        keep_n = max(1, int(np.ceil(pval * others.size)))
        threshold = np.partition(others, others.size - keep_n)[others.size - keep_n]
        keep = row >= threshold
        pruned[i, keep] = row[keep]
    np.fill_diagonal(pruned, 0.0)
    return pruned


def _eigengap_k(laplacian: np.ndarray, min_k: int, max_k: int) -> int:
    """Symmetric Laplacian -> ascending eigenvalues -> argmax gap within
    [min_k, max_k]. `eigvalsh` requires a symmetric input — the caller's
    max()-symmetrized affinity guarantees this."""
    n = laplacian.shape[0]
    max_k = max(1, min(max_k, n))
    min_k = max(1, min(min_k, max_k))
    if max_k <= 1:
        return max_k
    eigenvalues = np.sort(np.linalg.eigvalsh(laplacian))
    limit = min(max_k + 1, n)
    gaps = np.diff(eigenvalues[:limit])
    if len(gaps) == 0:
        return min_k
    # gaps[j] = eigenvalues[j+1] - eigenvalues[j]; a graph with exactly K
    # connected components has its LARGEST gap at index K-1 (between the
    # K-th and (K+1)-th smallest eigenvalue, 0-indexed) -- searching only
    # within [min_k, max_k] keeps the estimate inside the caller's known-
    # valid range instead of ever returning something it didn't ask for.
    lo = max(0, min_k - 1)
    hi = min(len(gaps), max_k)
    if hi <= lo:
        return min_k
    window = gaps[lo:hi]
    best = int(np.argmax(window)) + lo
    return best + 1


def estimate_num_speakers(
    embeddings: "np.ndarray | None",
    min_k: int = 1,
    max_k: int = 12,
    pval: float = 0.05,
) -> int:
    """Estimate the number of distinct speakers among `embeddings` (N, D)
    via row-pruned spectral eigengap. Returns a count clamped to
    [min_k, max_k]. Degenerate input (N < 2) returns a sane clamp rather
    than raising — best-effort, mirrors cluster_refine's own contract that
    a bad/degenerate estimate should fall back gracefully (the caller
    treats this as a HINT feeding the repair loop, never a pin), not take
    the pipeline down.
    """
    try:
        n = 0 if embeddings is None else embeddings.shape[0]
        min_k = max(1, int(min_k))
        max_k = max(min_k, int(max_k))
        if n == 0:
            return min_k
        if n == 1:
            return max(1, min(min_k, max_k))
        norm = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9)
        cos_affinity = np.clip(norm @ norm.T, -1.0, 1.0)
        # Non-negative affinity: a valid graph edge weight cannot be
        # negative (two near-opposite embeddings simply are NOT neighbors,
        # not a "negatively weighted" one) -- the standard spectral-
        # clustering affinity convention.
        cos_affinity = np.clip(cos_affinity, 0.0, 1.0)
        pruned = _row_pruned_affinity(cos_affinity, pval)
        affinity = np.maximum(pruned, pruned.T)  # symmetrize (row-pruning alone is not symmetric)
        degree = affinity.sum(axis=1)
        laplacian = np.diag(degree) - affinity
        k = _eigengap_k(laplacian, min_k, max_k)
        return int(max(min_k, min(max_k, k)))
    except Exception:
        return max(1, int(min_k)) if isinstance(min_k, (int, float)) else 1
