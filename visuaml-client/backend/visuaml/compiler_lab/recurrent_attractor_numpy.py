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

    def _project(self, points):
        return self._center + (points - self._center) @ self._power.T

    def __call__(self, states, *, fallback=None):
        points = self._points(states)
        inside = self._inside(points)
        if inside.all():
            return self._project(points)
        if fallback is None:
            raise ValueError("A state is outside the certified attractor box.")
        if not inside.any():
            return fallback(points)
        result = np.empty_like(points)
        result[inside] = self._project(points[inside])
        result[~inside] = fallback(points[~inside])
        return result


class GuardedAttractorReplay:
    """Run native blocks up to each checkpoint, then jump admitted states.

    The native callable takes a batch and a count of complete control
    periods. It must execute the same periodic transition as the
    certificate and preserve the row order. Inputs outside the certificate
    at all checkpoints finish through this callable.
    """

    def __init__(self, certificate, blocks, checkpoints, native):
        checkpoints = tuple(checkpoints)
        if (type(blocks) is not int or not checkpoints
                or any(type(k) is not int or not 0 <= k < blocks for k in checkpoints)
                or any(a >= b for a, b in zip(checkpoints[:-1], checkpoints[1:], strict=True))):
            raise ValueError("Expected increasing integer checkpoints before the end of replay.")
        self._readouts = tuple((k, BatchedAttractorReadout(certificate, blocks - k)) for k in checkpoints)
        self._blocks = blocks
        self._native = native

    def __call__(self, states):
        current = self._readouts[0][1]._points(states)
        if not len(current):
            return current.copy()
        pending = None
        finished = None
        cursor = 0
        for checkpoint, readout in self._readouts:
            if checkpoint > cursor:
                current = self._native(current, checkpoint - cursor)
                cursor = checkpoint
            inside = readout._inside(current)
            if inside.all():
                output = readout._project(current)
                if finished is None:
                    return output
                finished[pending] = output
                return finished
            if inside.any():
                if pending is None:
                    pending = np.arange(len(current))
                    finished = np.empty_like(current)
                finished[pending[inside]] = readout._project(current[inside])
                outside = ~inside
                pending = pending[outside]
                current = current[outside]
        tail = self._native(current, self._blocks - cursor)
        if finished is None:
            return tail
        finished[pending] = tail
        return finished
