"""VisuaML fast-weight trace alignment.

Compares two tapes of per-unit (head or position) activity in a shared feature
space.  The comparison is deliberately split in two independent halves:

  * discovery rows  -> centered PCA subspaces + principal angles -> candidate
    unit-to-unit assignment.  The assignment is frozen here and never revisited.
  * held-out rows   -> read-effect signatures scored under the frozen
    assignment, with ambiguity margins and permutation baselines.

Tapes are float arrays of shape (n_rows, n_units, n_features); the two tapes
must share n_rows and n_features but may differ in n_units.  NumPy only.
"""

from itertools import permutations
from operator import index

import numpy as np

__all__ = [
    "split_ids",
    "pca_subspace",
    "principal_angles",
    "subspace_similarity_matrix",
    "read_effect_signature",
    "signature_similarity_matrix",
    "greedy_assignment",
    "permutation_baseline",
    "align_tapes",
]


def _as_tape(tape, name):
    arr = np.asarray(tape, dtype=float)
    if arr.ndim != 3 or 0 in arr.shape:
        raise ValueError("%s must have shape (n_rows, n_units, n_features)" % name)
    if not np.all(np.isfinite(arr)):
        raise ValueError("%s contains non-finite values" % name)
    return arr


def split_ids(n_rows, discovery_frac=0.5, seed=0):
    """Frozen discovery/held-out row split.  Deterministic given (n_rows, seed)."""
    if not 0.0 < discovery_frac < 1.0:
        raise ValueError("discovery_frac must lie in (0, 1)")
    n_rows = index(n_rows)
    if n_rows < 4:
        raise ValueError(
            "alignment requires at least two discovery and two held-out rows"
        )
    ids = np.arange(n_rows)
    np.random.default_rng(seed).shuffle(ids)
    cut = min(max(round(discovery_frac * n_rows), 2), n_rows - 2)
    return np.sort(ids[:cut]), np.sort(ids[cut:])


def pca_subspace(X, n_components):
    """Top principal directions of X (rows = observations), centered in-place.

    Returns (basis (n_features, k), explained_variance_ratio (k,), mean).
    """
    X = np.asarray(X, dtype=float)
    n_components = index(n_components)
    if (
        X.ndim != 2
        or X.shape[0] < 2
        or X.shape[1] == 0
        or n_components <= 0
        or not np.isfinite(X).all()
    ):
        raise ValueError(
            "PCA requires a finite row matrix and positive component count"
        )
    mean = X.mean(axis=0)
    Xc = X - mean
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    limit = s[0] * np.finfo(float).eps * max(X.shape)
    rank = int(np.count_nonzero(s > limit))
    k = min(n_components, rank)
    relative = s / s[0] if rank else np.zeros_like(s)
    total = float(relative @ relative)
    ratio = relative[:k] ** 2 / total if rank else np.empty(0)
    return vt[:k].T, ratio, mean


def principal_angles(basis_a, basis_b):
    """Principal angles (radians, ascending) between two orthonormal bases."""
    a, b = (np.asarray(basis, dtype=float) for basis in (basis_a, basis_b))
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[0] != b.shape[0]
        or any(not np.isfinite(arr).all() for arr in (a, b))
    ):
        raise ValueError("principal angles require finite bases in one feature space")
    qa, qb = (np.linalg.svd(arr, full_matrices=False) for arr in (a, b))
    a_rank = (
        (qa[1] > qa[1][0] * np.finfo(float).eps * max(a.shape))
        if qa[1].size
        else np.empty(0, dtype=bool)
    )
    b_rank = (
        (qb[1] > qb[1][0] * np.finfo(float).eps * max(b.shape))
        if qb[1].size
        else np.empty(0, dtype=bool)
    )
    qa, qb = qa[0][:, a_rank], qb[0][:, b_rank]
    s = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return np.arccos(np.clip(s, -1.0, 1.0))


def _subspace_score(basis_a, basis_b):
    """Mean squared overlap, including unmatched dimensions as zero."""
    ang = principal_angles(basis_a, basis_b)
    return (
        float(np.sum(np.cos(ang) ** 2) / max(basis_a.shape[1], basis_b.shape[1]))
        if ang.size
        else 0.0
    )


def subspace_similarity_matrix(tape_a, tape_b, rows, n_components):
    """Principal-angle similarity between every unit of A and every unit of B."""
    ua, ub = tape_a.shape[1], tape_b.shape[1]
    bases_a = [pca_subspace(tape_a[rows, u, :], n_components)[0] for u in range(ua)]
    bases_b = [pca_subspace(tape_b[rows, u, :], n_components)[0] for u in range(ub)]
    sim = np.empty((ua, ub))
    for i, ba in enumerate(bases_a):
        for j, bb in enumerate(bases_b):
            sim[i, j] = _subspace_score(ba, bb)
    return sim


def read_effect_signature(X, reads, ridge=1e-6):
    """Per-read-channel effect on unit activity: ridge least squares, centered.

    X: (n_rows, n_features), reads: (n_rows, n_channels).  Returns (n_channels,
    n_features) of effects, both sides centered so the signature is free of the
    unit's mean offset and of the read base rates.
    """
    X = np.asarray(X, dtype=float)
    R = np.asarray(reads, dtype=float)
    if R.ndim == 1:
        R = R[:, None]
    if (
        X.ndim != 2
        or R.ndim != 2
        or min(X.shape, default=0) < 1
        or min(R.shape, default=0) < 1
        or (
            R.shape[0] != X.shape[0]
            or not np.isfinite(X).all()
            or not np.isfinite(R).all()
        )
    ):
        raise ValueError(
            "reads and activity must be finite matrices with matching rows"
        )
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")
    Rc = R - R.mean(axis=0)
    Xc = X - X.mean(axis=0)
    gram = Rc.T @ Rc + ridge * np.eye(Rc.shape[1])
    return np.linalg.solve(gram, Rc.T @ Xc)


def _cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def signature_similarity_matrix(tape_a, tape_b, rows, reads, ridge=1e-6):
    """Cosine similarity of flattened read-effect signatures on the given rows."""
    r = np.asarray(reads, dtype=float)[rows]
    sa = [
        read_effect_signature(tape_a[rows, u, :], r, ridge).ravel()
        for u in range(tape_a.shape[1])
    ]
    sb = [
        read_effect_signature(tape_b[rows, u, :], r, ridge).ravel()
        for u in range(tape_b.shape[1])
    ]
    sim = np.empty((len(sa), len(sb)))
    for i, a in enumerate(sa):
        for j, b in enumerate(sb):
            sim[i, j] = _cosine(a, b)
    return sim


def greedy_assignment(sim):
    """Greedy one-to-one matching with each assigned pair's row-wise margin."""
    sim = np.asarray(sim, dtype=float)
    if sim.ndim != 2 or not sim.size or not np.isfinite(sim).all():
        raise ValueError("similarities must be a finite nonempty matrix")
    ua, ub = sim.shape
    margins = np.zeros(ua, dtype=float)
    runners = np.full(ua, -1, dtype=int)
    work = sim.copy()
    pairs = []
    for _ in range(min(ua, ub)):
        i, j = np.unravel_index(int(np.argmax(work)), work.shape)
        pairs.append((int(i), int(j)))
        if ub > 1:
            other = sim[i].copy()
            other[j] = -np.inf
            runners[i] = int(np.argmax(other))
            margins[i] = sim[i, j] - other[runners[i]]
        work[i, :] = -np.inf
        work[:, j] = -np.inf
    pairs.sort()
    return pairs, margins, runners


def permutation_baseline(score_matrix, pairs, n_permutations=2000, seed=0, max_exact=8):
    """Compare frozen held-out pairs with exact or seeded target relabellings."""
    scores = np.asarray(score_matrix, dtype=float)
    if scores.ndim != 2 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("null comparison needs a finite nonempty matrix")
    rows, cols = (
        (np.asarray(values, dtype=int) for values in zip(*pairs, strict=True))
        if pairs
        else (np.empty(0, dtype=int), np.empty(0, dtype=int))
    )
    if (
        not rows.size
        or len(set(rows)) != len(rows)
        or len(set(cols)) != len(cols)
        or (
            rows.min() < 0
            or cols.min() < 0
            or rows.max() >= scores.shape[0]
            or cols.max() >= scores.shape[1]
        )
    ):
        raise ValueError("null comparison requires valid one-to-one pairs")
    width = scores.shape[1]
    draws = index(n_permutations)
    limit = index(max_exact)
    if draws < 1 or not 0 <= limit <= 8:
        raise ValueError(
            "positive permutation draws and an exact ceiling from zero through eight required"
        )
    observed = float(np.mean(scores[rows, cols]))
    exact = width <= limit
    rng = np.random.default_rng(seed)
    sampled = (
        permutations(range(width))
        if exact
        else (rng.permutation(width) for _ in range(draws))
    )
    null = np.fromiter(
        (np.mean(scores[rows, np.asarray(mapping)[cols]]) for mapping in sampled),
        dtype=float,
    )
    mean, std = float(np.mean(null)), float(np.std(null))
    tied_or_better = int(np.sum(null >= observed - 1e-12))
    return {
        "observed": observed,
        "null_mean": mean,
        "null_std": std,
        "z": (observed - mean) / std if std > 0 else None,
        "p_value": tied_or_better / null.size
        if exact
        else (1 + tied_or_better) / (1 + null.size),
        "exact": exact,
        "n_permutations": int(null.size),
    }


def align_tapes(
    tape_a,
    tape_b,
    reads,
    n_components=4,
    discovery_frac=0.5,
    seed=0,
    ridge=1e-6,
    ambiguity_tol=0.02,
    n_permutations=2000,
    max_exact=8,
):
    """Full independent alignment of two tapes.

    Candidates are selected from discovery-row PCA subspaces and principal
    angles, then frozen; the held-out rows only ever *score* that frozen
    assignment via read-effect signatures.
    """
    A = _as_tape(tape_a, "tape_a")
    B = _as_tape(tape_b, "tape_b")
    if A.shape[0] != B.shape[0]:
        raise ValueError("tapes must share n_rows")
    if A.shape[2] != B.shape[2]:
        raise ValueError("tapes must share n_features")
    R = np.asarray(reads, dtype=float)
    if R.ndim == 1:
        R = R[:, None]
    if (
        R.ndim != 2
        or R.shape[1] == 0
        or R.shape[0] != A.shape[0]
        or not np.isfinite(R).all()
    ):
        raise ValueError("reads must have finite values and one row per tape row")
    if not np.isfinite(ambiguity_tol) or ambiguity_tol < 0:
        raise ValueError("ambiguity_tol must be finite and nonnegative")

    disc_ids, held_ids = split_ids(A.shape[0], discovery_frac, seed)

    disc_sim = subspace_similarity_matrix(A, B, disc_ids, n_components)
    pairs, margins, runners = greedy_assignment(disc_sim)

    held_sim = signature_similarity_matrix(A, B, held_ids, R, ridge)
    held_subspace = subspace_similarity_matrix(A, B, held_ids, n_components)

    baseline = permutation_baseline(held_sim, pairs, n_permutations, seed, max_exact)

    matches = []
    for i, j in pairs:
        matches.append(
            {
                "unit_a": i,
                "unit_b": j,
                "discovery_similarity": float(disc_sim[i, j]),
                "discovery_margin": float(margins[i]) if runners[i] >= 0 else None,
                "runner_up_b": int(runners[i]) if runners[i] >= 0 else None,
                "ambiguous": bool(
                    (runners[i] >= 0 and margins[i] < ambiguity_tol)
                    or disc_sim[i, j] == 0
                ),
                "heldout_signature_similarity": float(held_sim[i, j]),
                "heldout_subspace_similarity": float(held_subspace[i, j]),
                "principal_angles": principal_angles(
                    pca_subspace(A[held_ids][:, i, :], n_components)[0],
                    pca_subspace(B[held_ids][:, j, :], n_components)[0],
                ).tolist(),
            }
        )

    n_amb = int(sum(m["ambiguous"] for m in matches))
    return {
        "discovery_ids": disc_ids,
        "heldout_ids": held_ids,
        "discovery_similarity": disc_sim,
        "heldout_signature_similarity": held_sim,
        "heldout_subspace_similarity": held_subspace,
        "matches": matches,
        "n_ambiguous": n_amb,
        "ambiguity_rate": n_amb / len(matches),
        "min_margin": min(
            (
                m["discovery_margin"]
                for m in matches
                if m["discovery_margin"] is not None
            ),
            default=None,
        ),
        "mean_heldout_similarity": baseline["observed"],
        "permutation_baseline": baseline,
        "params": {
            "n_components": int(n_components),
            "discovery_frac": float(discovery_frac),
            "seed": int(seed),
            "ridge": float(ridge),
            "ambiguity_tol": float(ambiguity_tol),
        },
    }
