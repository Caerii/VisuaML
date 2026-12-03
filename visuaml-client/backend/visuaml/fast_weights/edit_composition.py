"""Propagate signed, time-indexed writes through a fixed recurrent trajectory."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EditReadout:
    """One column per write, including zeros before it was inserted."""

    coefficients: np.ndarray
    output_shift: np.ndarray
    separate_bounds: np.ndarray
    composed_bounds: np.ndarray


def _matrix(value, name):
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite matrix.")
    return matrix


def transport_rank_one(keys, retention, strength, queries, times, left, right):
    """Transport writes inserted before a step, then read after that step.

    A write is an outer product of one row each of `left` and `right`.
    Keys, gates, and query vectors are held fixed. Right factors are in the
    final readout's coordinate system, including any fixed value projection.
    """
    keys, queries = _matrix(keys, "keys"), _matrix(queries, "queries")
    left, right = _matrix(left, "left factors"), _matrix(right, "right factors")
    times = np.asarray(times)
    retention, strength = (np.asarray(gate, dtype=np.float64) for gate in (retention, strength))
    t, width = keys.shape
    count = len(left)
    if (queries.shape != (t, width) or left.shape[1] != width or right.shape[0] != count
            or right.shape[1] < 2 or times.shape != (count,) or times.dtype.kind not in "iu"
            or not np.all((times >= 0) & (times < t))):
        raise ValueError("Write times, factors, keys, and queries do not share one trajectory.")
    for gate in (retention, strength):
        if gate.shape != (t,) or not np.all((gate >= 0) & (gate <= 1)):
            raise ValueError("Each step requires finite retention and write gates in [0, 1].")

    work = np.zeros_like(left)
    coefficients = np.zeros((t, count))
    with np.errstate(over="raise", invalid="raise"):
        for i, (key, a, b, query) in enumerate(zip(keys, retention, strength, queries, strict=True)):
            new = times == i
            work[new] = left[new]
            # Rows store left factors transposed; the one-step operator is symmetric.
            work = a * (work - b * (work @ key)[:, None] * key)
            coefficients[i] = work @ query
        shift = coefficients @ right
        separate = np.abs(coefficients) @ np.ptp(right, axis=1)
        composed = np.ptp(shift, axis=1)
    return EditReadout(coefficients, shift, separate, composed)


def certify_guard_rows(clean_scores, protected_classes, readout, *, tolerance=0.):
    """Compare triangle bounds, composed ranges, and the target-specific certificate.

    These are strict-winner checks. The tolerance is an explicit caller-provided
    margin cushion; it does not infer floating-point uncertainty.
    """
    clean = _matrix(clean_scores, "clean scores")
    classes = np.asarray(protected_classes)
    if (clean.shape != readout.output_shift.shape or clean.shape[1] < 2
            or classes.shape != (len(clean),) or classes.dtype.kind not in "iu"
            or not np.all((classes >= 0) & (classes < clean.shape[1]))
            or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError("Guard classes, scores, and transported edits do not align.")
    row = np.arange(len(clean))
    with np.errstate(over="raise", invalid="raise"):
        def margin(scores):
            rivals = scores.copy()
            rivals[row, classes] = -np.inf
            return scores[row, classes] - rivals.max(axis=1)

        before = margin(clean)
        after = margin(clean + readout.output_shift)
    return {"separate": before > readout.separate_bounds + tolerance,
            "composed": before > readout.composed_bounds + tolerance,
            "target_specific": after > tolerance,
            "clean_margin": before, "edited_margin": after}
