"""Conservative fixed-state query-ball margins for hybrid memory readouts."""

import numpy as np


def one_hot_attention_margin_lower(lower_weights, upper_weights, labels, target, classes):
    """Minimize each attention contrast over independent positive weight intervals."""
    low, high = (np.asarray(x, dtype=np.float64) for x in (lower_weights, upper_weights))
    labels = np.asarray(labels)
    if (low.ndim != 1 or high.shape != low.shape or labels.shape != low.shape
            or labels.dtype.kind not in "iu" or not 0 <= target < classes
            or not ((labels >= 0) & (labels < classes)).all()
            or not (np.isfinite(low).all() and np.isfinite(high).all())
            or low.min(initial=0) < 0 or np.any(high < low) or low.sum() <= 0):
        raise ValueError("Expected positive-total ordered weight bounds and integer class labels.")
    positive, negative = labels == target, labels[None] == np.arange(classes)[:, None]
    neutral = ~positive[None] & ~negative
    numer = low[positive].sum() - (negative * high).sum(-1)
    outside = np.where(numer >= 0, neutral @ high, neutral @ low)
    result = numer / (low[positive].sum() + (negative * high).sum(-1) + outside)
    result[target] = np.inf
    return result


def hybrid_margin_lower(query, keys, labels, state, target, radius, temperature, alpha, scale):
    """Lower-bound target-vs-rival margins for every query within an L2 ball.

    Keys, value labels and recurrent state are fixed. The value rows are
    one-hot under `labels`, and the hybrid has softmax plus linear reads.
    The formula is exact as a bound in real arithmetic. Floating-point
    callers should supply a cushion when deciding whether a margin is strict.
    """
    query, keys, state = (np.asarray(x, dtype=np.float64) for x in (query, keys, state))
    if (query.ndim != 1 or keys.ndim != 2 or state.ndim != 2 or not len(keys)
            or keys.shape[1] != query.size or state.shape[0] != query.size
            or not 0 <= target < state.shape[1]
            or not np.isfinite([radius, temperature, alpha, scale]).all()
            or radius < 0 or temperature < 0 or not 0 <= alpha <= 1 or scale <= 0
            or not all(np.isfinite(x).all() for x in (query, keys, state))):
        raise ValueError("Mismatched or nonfinite hybrid read parameters.")
    # Removing a common key component leaves the probabilities unchanged.
    centered = keys - keys.mean(axis=0)
    logits = temperature * (centered @ query)
    spread = temperature * radius * np.linalg.norm(centered, axis=1)
    # Choose one scale for all endpoints. Excessively underflowed boxes fail closed.
    origin = max(logits + spread)
    lo, hi = (np.exp(logits + sign*spread - origin) for sign in (-1, 1))
    attention = one_hot_attention_margin_lower(lo, hi, labels, target, state.shape[-1])
    attention[target] = 0.
    difference = state[:, target:target+1] - state
    recurrent = query @ difference - radius * np.linalg.norm(difference, axis=0)
    result = scale * (alpha * attention + (1-alpha) * recurrent)
    result[target] = np.inf
    return result
