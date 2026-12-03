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


def decayed_delta_write_commutator(state, first_key, first_value, first_strength, first_decay,
                                  second_key, second_value, second_strength, second_decay):
    """Difference between the two fixed write orders, with decay before each write.

    The first write maps S to d*S + strength*key*(value - key @ (d*S)).
    Keys, values, strengths and decays are held fixed when swapping order.
    This does not predict changes in the operands when a full model is rerun.
    """
    s, a, x, b, y = (np.asarray(value, dtype=np.float64)
                      for value in (state, first_key, first_value, second_key, second_value))
    scalars = np.asarray([first_strength, first_decay, second_strength, second_decay], dtype=np.float64)
    if (s.ndim != 2 or a.shape != (s.shape[0],) or b.shape != a.shape
            or x.shape != (s.shape[1],) or y.shape != x.shape
            or not all(np.isfinite(v).all() for v in (s, a, x, b, y))
            or scalars.shape != (4,) or not np.isfinite(scalars).all()):
        raise ValueError('Expected finite compatible state, keys, values, strengths and decays.')
    alpha, da, beta, db = scalars
    return (alpha*(db-1)*np.outer(a, x) + beta*(1-da)*np.outer(b, y)
            + alpha*beta*(a @ b)*(da*np.outer(a, y-db*(b @ s))
                                  - db*np.outer(b, x-da*(a @ s))))
