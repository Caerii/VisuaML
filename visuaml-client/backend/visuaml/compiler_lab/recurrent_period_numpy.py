"""Reuse a certified scalar recurrent block on batched float64 inputs."""

import numpy as np

from .recurrent_line_numpy import BatchedLineReadout
from .recurrent_period import ClosedLineBlock


class BatchedClosedLineBlock:
    """Iterate parameters and reconstruct the full state once, at the end.

    Closure is certified for rational execution. Floating arithmetic may
    amplify approximation errors or exit the interval and raise ValueError.
    """

    def __init__(self, block: ClosedLineBlock):
        self._readout = BatchedLineReadout(block.readout)
        self._slopes = np.array([float(coord.slope) for coord in block.line])
        self._offsets = np.array([float(coord.offset) for coord in block.line])

    def __call__(self, parameters, repeats):
        if type(repeats) is not int or repeats < 1:
            raise ValueError("Expected a positive integer number of blocks.")
        for _ in range(repeats):
            parameters = self._readout(parameters)[..., 0]
        return parameters[..., None] * self._slopes + self._offsets
