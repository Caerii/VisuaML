"""Order difference of two affine residual writes in a delta memory."""

import numpy as np


def delta_write_commutator(state, first_key, first_value, first_strength,
                          second_key, second_value, second_strength):
    """Return second-after-first minus first-after-second, with fixed operands."""
    s, a, x, b, y = (
        np.asarray(value, dtype=np.float64)
        for value in (state, first_key, first_value, second_key, second_value)
    )
    if (s.ndim != 2 or a.shape != (s.shape[0],) or b.shape != a.shape
            or x.shape != (s.shape[1],) or y.shape != x.shape
            or not all(np.isfinite(v).all() for v in (s, a, x, b, y))
            or not np.isfinite([first_strength,second_strength]).all()):
        raise ValueError("Expected finite compatible state, keys, values and write strengths.")
    first_error = x - a @ s
    second_error = y - b @ s
    overlap = float(a @ b)
    return first_strength * second_strength * overlap * (
        np.outer(a, second_error) - np.outer(b, first_error)
    )
