"""Use a certified recurrent attractor as a batched guarded matrix readout."""

import numpy as np

from .recurrent_attractor import AffineAttractor
from .recurrent_line_numpy import _float_ceiling, _float_floor


class BatchedAttractorReadout:
    """Select the exact rational box on float64 inputs, then use a float64 power."""

    def __init__(self, certificate: AffineAttractor, blocks: int):
        if type(blocks) is not int or blocks < 1:
            raise ValueError("Expected a positive integer block count.")
        self._center = np.array([float(x) for x in certificate.center])
        self._lo = np.array([_float_ceiling(c - r) for c, r in zip(certificate.center, certificate.radii, strict=True)])
        self._hi = np.array([_float_floor(c + r) for c, r in zip(certificate.center, certificate.radii, strict=True)])
        if np.any(self._lo > self._hi):
            raise ValueError("The certified box contains no float64 states.")
        self._power = np.linalg.matrix_power(np.asarray(certificate.matrix, dtype=np.float64), blocks)

    def _points(self, states):
        points = np.asarray(states, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != len(self._center) or not np.isfinite(points).all():
            raise ValueError("Expected finite batched states of the certified dimension.")
        return points

    def _inside(self, points):
        return ((points >= self._lo) & (points <= self._hi)).all(axis=1)

    def contains(self, states):
        return self._inside(self._points(states))

    def __call__(self, states, *, fallback=None):
        points = self._points(states)
        inside = self._inside(points)
        if inside.all():
            return self._center + (points - self._center) @ self._power.T
        if fallback is None:
            raise ValueError("A state is outside the certified attractor box.")
        if not inside.any():
            return fallback(points)
        result = np.empty_like(points)
        result[inside] = self._center + (points[inside] - self._center) @ self._power.T
        result[~inside] = fallback(points[~inside])
        return result
