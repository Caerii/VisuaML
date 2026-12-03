"""Calibration primitives for selective boolean decisions with an exact fallback."""

from fractions import Fraction

import numpy as np


def wrong_branch_margin(predicted, actual):
    """Put zero on correct gates and absolute predicted margin on mistakes."""
    predicted = np.asarray(predicted, dtype=float)
    actual = np.asarray(actual)
    if actual.shape != predicted.shape or actual.dtype.kind != "b" or not np.isfinite(predicted).all():
        raise ValueError("Expected finite predicted margins and equally shaped boolean gate labels.")
    return np.where((predicted > 0) != actual, np.abs(predicted), 0.)


def conformal_gate_cutoff(scores, risk=.10):
    """Return the split-conformal cutoff for independent calibration units.

    For episode-level gate admission, each input score must be a maximum
    over one complete episode. Accept only a strict margin above the
    returned cutoff. An infinite cutoff means every query falls back.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("Expected a nonempty vector of finite nonnegative calibration scores.")
    error = Fraction(str(risk))
    if not 0 < error < 1:
        raise ValueError("Risk must lie strictly between zero and one.")
    coverage = (1-error)*(len(scores)+1)
    rank = -(-coverage.numerator // coverage.denominator)
    return float(np.partition(scores, rank-1)[rank-1]) if rank <= len(scores) else np.inf
