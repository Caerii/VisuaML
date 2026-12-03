"""Evaluate exact recurrent line partitions on batches of float64 parameters."""

from math import inf, nextafter

import numpy as np

from .recurrent_line import LineRestriction


def _float_ceiling(boundary):
    nearest = float(boundary)
    return nextafter(nearest, inf) if nearest < boundary else nearest


def _float_floor(boundary):
    nearest = float(boundary)
    return nextafter(nearest, -inf) if nearest > boundary else nearest


class BatchedLineReadout:
    """Lower exact partitions with exact interval selection for float64 inputs.

    The affine output uses rounded coefficients and ordinary float64 arithmetic.
    Its value need not be bitwise identical to a step-by-step floating rollout.
    """

    def __init__(self, restriction: LineRestriction):
        regions = restriction.regions
        self._lower = _float_ceiling(regions[0].lower)
        self._upper = _float_floor(regions[-1].upper)
        if self._lower > self._upper:
            raise ValueError("The compiled interval contains no float64 parameters.")
        self._cuts = np.array([_float_ceiling(region.lower) for region in regions[1:]])
        self._slopes = np.array([[float(line.slope) for line in region.state] for region in regions])
        self._offsets = np.array([[float(line.offset) for line in region.state] for region in regions])

    def __call__(self, parameters):
        """Return the final state at each parameter, with state on the last axis."""
        points = np.asarray(parameters, dtype=np.float64)
        if not ((points >= self._lower) & (points <= self._upper)).all():
            raise ValueError("Parameters must be finite and inside the compiled interval.")
        if len(self._cuts) == 0:
            return points[..., None] * self._slopes[0] + self._offsets[0]
        regions = self._cuts.searchsorted(points, side="right")
        return points[..., None] * self._slopes[regions] + self._offsets[regions]
