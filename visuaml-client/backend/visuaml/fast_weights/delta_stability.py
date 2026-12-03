"""Exact one-step difference gain for fixed-input gated delta memories."""
import numpy as np


def delta_difference_gain(key, strength, decay):
    """Return the Euclidean operator norm of d*(I - strength*k*k.T).

    This bounds the Frobenius norm of the difference between two states
    under the same key, value, strength and decay. It does not bound a model
    whose later keys or gates change in response to that difference.
    """
    k = np.asarray(key, dtype=np.float64)
    scalars = np.asarray([strength, decay], dtype=np.float64)
    if k.ndim != 1 or k.size == 0 or not np.isfinite(k).all() or scalars.shape != (2,) or not np.isfinite(scalars).all():
        raise ValueError('expected a nonempty finite key and finite scalar strength and decay')
    strength, decay = scalars
    along_key = abs(1 - strength*float(k @ k))
    return abs(decay)*(along_key if k.size == 1 else max(1., along_key))
