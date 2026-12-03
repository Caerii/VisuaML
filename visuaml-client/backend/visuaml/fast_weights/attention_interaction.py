"""Exact fixed-query key/value factorization at the attention read boundary."""

import numpy as np


def relocate_probability(probabilities, slot, logit_delta):
    """Apply one slot's logit offset to a normalized probability vector."""
    p = np.asarray(probabilities, dtype=np.float64)
    if (p.ndim != 1 or not 0 <= slot < len(p) or not np.isfinite(logit_delta)
            or not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1, rtol=0, atol=1e-10)):
        raise ValueError("Expected a finite normalized probability vector, a valid slot, and a finite offset.")
    rest = p[:slot].sum() + p[slot + 1:].sum()
    # At zero support or full support there is no mass to move.
    if p[slot] <= 0 or rest <= 0:
        return p.copy()
    odds = np.log(p[slot]) - np.log(rest) + logit_delta
    if odds >= 0:
        e = np.exp(-odds)
        slot_mass, other_mass = 1 / (1 + e), e / (1 + e)
    else:
        e = np.exp(odds)
        slot_mass, other_mass = e / (1 + e), 1 / (1 + e)
    new = p.copy()
    new[slot] = 0.
    new = (new / rest) * other_mass
    new[slot] = slot_mass
    return new


def fixed_query_components(probabilities, changed_probabilities, values, value_delta):
    """Return the key-only, value-only, and joint-minus-additive read shifts."""
    p, q, v, dv = (np.asarray(x, dtype=np.float64) for x in
                   (probabilities, changed_probabilities, values, value_delta))
    if (p.ndim != 1 or q.shape != p.shape or v.ndim != 2 or dv.shape != v.shape
            or len(v) != len(p) or not all(np.isfinite(x).all() for x in (p, q, v, dv))):
        raise ValueError("Attention probabilities and value rows must describe one finite read.")
    return (q - p) @ v, p @ dv, (q - p) @ dv
