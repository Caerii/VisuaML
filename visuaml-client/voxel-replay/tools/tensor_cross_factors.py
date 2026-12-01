"""Recover sampled interaction factors from crosses of a partially observed matrix."""
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.chebyshev import chebfit, chebvander


@dataclass(frozen=True)
class CrossFactors:
    left: np.ndarray
    core: np.ndarray
    right: np.ndarray
    pivots: tuple
    pilot_singular_values: tuple
    certified_rank_floor: int

    @classmethod
    def from_record(cls, record):
        payload = record["factors"]
        left, core, right = (np.asarray(payload[name], dtype=np.float64) for name in ("left", "core", "right"))
        pivots = tuple(map(tuple, record["pivots"]))
        rank = len(pivots)
        floor = record["rank_floor"]
        singular = tuple(record["pilot_singular_values"])
        if (core.shape != (rank, rank) or left.ndim != 2 or right.ndim != 2 or not len(left) or not len(right)
                or left.shape[1] != rank or right.shape[1] != rank
                or not all(np.isfinite(array).all() for array in (left, core, right, singular))
                or type(floor) is not int or not rank <= floor <= len(singular)):
            raise ValueError("invalid stored factor dimensions or rank evidence")
        return cls(left, core, right, pivots, singular, floor)

    def evaluate(self, x, y):
        left = evaluate_factors(x, self.left)
        right = evaluate_factors(y, self.right)
        return np.einsum("...i,ij,...j->...", left, self.core, right, optimize=True)


def evaluate_factors(values, coefficients):
    return chebvander(values, len(coefficients) - 1) @ coefficients


def recover_cross(nodes, read, pilot, *, error_bound, max_rank, degree):
    """Use complete pivoting on a pilot grid, then request only pivot lines.

    read(rows, columns) returns their Cartesian product and must reuse repeated
    observations. error_bound applies to each matrix entry. The reported rank
    floor only concerns the pilot matrix.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    pilot = tuple(pilot)
    if (nodes.ndim != 1 or not np.isfinite(nodes).all() or np.any(np.abs(nodes) > 1)
            or np.any(np.diff(nodes) <= 0) or not 0 <= degree < len(nodes)):
        raise ValueError("nodes must increase on [-1, 1] and determine the polynomial degree")
    if (not pilot or len(set(pilot)) != len(pilot) or any(not 0 <= i < len(nodes) for i in pilot)
            or not 1 <= max_rank <= len(pilot) or not np.isfinite(error_bound) or error_bound < 0):
        raise ValueError("invalid pilot, rank limit, or error bound")
    def sample(rows, columns):
        values = np.asarray(read(rows, columns), dtype=np.float64)
        if values.shape != (len(rows), len(columns)) or not np.isfinite(values).all():
            raise ValueError("readout must provide a finite matrix for each request")
        return values

    probe = sample(pilot, pilot)
    singular = np.linalg.svd(probe, compute_uv=False)
    noise_norm = len(pilot) * error_bound
    roundoff_floor = np.finfo(np.float64).eps * len(pilot) * singular[0]
    floor = int(np.count_nonzero(singular > noise_norm + roundoff_floor))
    rank = min(max_rank, floor)
    if rank == 0:
        return CrossFactors(np.empty((degree + 1, 0)), np.empty((0, 0)),
                            np.empty((degree + 1, 0)), (), tuple(singular.tolist()), floor)
    residual = probe.copy()
    rows, cols = [], []
    for _ in range(rank):
        i, j = np.unravel_index(np.argmax(np.abs(residual)), residual.shape)
        rows.append(pilot[i])
        cols.append(pilot[j])
        residual -= np.outer(residual[:, j], residual[i, :]) / residual[i, j]
        residual[i, :] = 0.
        residual[:, j] = 0.
    all_nodes = tuple(range(len(nodes)))
    left = sample(all_nodes, cols)
    right = sample(rows, all_nodes).T
    intersection = sample(rows, cols)
    # Normalize the spans before interpolation. The core absorbs the gauge.
    u, s, va = np.linalg.svd(left, full_matrices=False)
    v, t, vb = np.linalg.svd(right, full_matrices=False)
    core = (s[:, None] * va) @ np.linalg.solve(intersection, vb.T * t[None, :])
    return CrossFactors(chebfit(nodes, u, degree), core, chebfit(nodes, v, degree),
                        tuple(zip(rows, cols, strict=True)), tuple(singular.tolist()), floor)
