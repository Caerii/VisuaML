"""VisuaML fast-weight contrast sets.

Target-versus-rivals scoring utilities built on NumPy only.

Conventions
-----------
``scores``   : float array ``(N, C)`` -- one row per example, one column per
               candidate.
``targets``  : int array ``(N,)`` -- column index of the positive candidate.
``valid``    : optional bool array ``(N, C)`` -- ``False`` entries are masked
               out entirely (they can never be rivals and never contribute to
               the partition function).

Rules
-----
* Rival ordering is by descending score; **ties are broken by the smaller
  column index**, so the ordering is deterministic and stable.
* A row whose target column is masked (or whose target is out of range) is an
  *inactive* row: its loss is ``0.0`` and its whole gradient row is ``0.0``.
* Margins are computed **exactly** as ``target - best rival`` (no softmax
  surrogate). A margin of exactly ``0.0`` is a tie and is *not* counted as a
  win by :func:`margin_accuracy`.
* Rows with no eligible rival get margin ``+inf`` and loss ``0.0``.
* Padding for short rival lists is index ``-1`` with score ``-inf``.
"""

from __future__ import annotations

from operator import index

import numpy as np

__all__ = [
    "select_rivals",
    "logsumexp_rows",
    "contrast_loss",
    "exact_margin",
    "margin_accuracy",
    "check_gradient",
]

_NEG_INF = -np.inf


def _prepare(scores, targets, valid=None):
    """Validate inputs and return ``(scores, targets, eligible, active)``.

    ``eligible`` marks candidates usable as rivals; ``active`` marks rows whose
    target is itself usable.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("scores must be 2-D (N, C), got shape %r" % (scores.shape,))
    n, c = scores.shape
    if c == 0:
        raise ValueError("scores must have at least one candidate column")

    targets = np.asarray(targets)
    if targets.ndim != 1 or targets.shape[0] != n:
        raise ValueError("targets must have shape (%d,), got %r" % (n, targets.shape))
    if not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("targets must be an integer array")
    targets = targets.astype(np.intp, copy=True)

    if valid is None:
        mask = np.ones((n, c), dtype=bool)
    else:
        mask = np.asarray(valid, dtype=bool)
        if mask.shape != (n, c):
            raise ValueError("valid must have shape %r, got %r" % ((n, c), mask.shape))
        mask = mask.copy()

    # Non-finite scores are treated as masked rather than poisoning the row.
    mask &= np.isfinite(scores)

    in_range = (targets >= 0) & (targets < c)
    safe_t = np.where(in_range, targets, 0)
    rows = np.arange(n, dtype=np.intp)
    active = in_range & mask[rows, safe_t]

    eligible = mask.copy()
    eligible[rows, safe_t] = False  # the target is never its own rival
    eligible[~active] = False
    return scores, safe_t, eligible, active


def select_rivals(scores, targets, k=1, valid=None):
    """Return the ``k`` strongest rivals per row, sorted best-first.

    Returns
    -------
    idx : int array ``(N, k)``
        Rival column indices; ``-1`` where fewer than ``k`` rivals exist.
    rscores : float array ``(N, k)``
        Matching scores; ``-inf`` in padded slots.
    """
    k = index(k)
    if k < 0:
        raise ValueError("k must be non-negative")
    scores, _, eligible, _ = _prepare(scores, targets, valid)
    n, c = scores.shape
    k = min(k, c)

    keyed = np.where(eligible, scores, _NEG_INF)
    cols = np.broadcast_to(np.arange(c, dtype=np.intp), (n, c))
    # Primary key: descending score. Secondary key: ascending column index.
    order = np.lexsort((cols, -keyed), axis=-1)[:, :k]

    idx = order.astype(np.intp)
    rscores = np.take_along_axis(scores, idx, axis=-1)
    ok = np.take_along_axis(eligible, idx, axis=-1)
    idx = np.where(ok, idx, -1)
    rscores = np.where(ok, rscores, _NEG_INF)
    return idx, rscores


def logsumexp_rows(values):
    """Row-wise stable log-sum-exp; all ``-inf`` rows yield ``-inf``."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("values must be 2-D")
    mx = np.max(values, axis=-1)
    finite = np.isfinite(mx)
    shift = np.where(finite, mx, 0.0)[:, None]
    total = np.sum(np.exp(values - shift), axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(finite, shift[:, 0] + np.log(total), mx)


def contrast_loss(scores, targets, k=1, valid=None):
    """Softmax contrast loss of the target against its ``k`` best rivals.

    ``loss[i] = logsumexp(target, rivals) - target``.

    Returns ``(loss, grad)`` where ``grad`` has the shape of ``scores`` and is
    the gradient of ``loss.sum()``. Inactive rows are zero in both outputs.
    """
    scores_arr, safe_t, _, active = _prepare(scores, targets, valid)
    n, c = scores_arr.shape
    rows = np.arange(n, dtype=np.intp)

    idx, rscores = select_rivals(scores_arr, targets, k, valid)
    tgt = scores_arr[rows, safe_t]

    # Column 0 is the target, columns 1.. are the rivals.
    pool = np.concatenate([np.where(active, tgt, 0.0)[:, None], rscores], axis=-1)
    pool = np.where(active[:, None], pool, _NEG_INF)
    pool[~active, 0] = 0.0  # keep inactive rows finite; they are zeroed later

    shifted = pool - np.max(pool, axis=-1, keepdims=True)
    weights = np.exp(shifted)
    total = weights.sum(axis=-1, keepdims=True)
    probs = weights / total
    loss = np.where(active, np.log(total[:, 0]) - shifted[:, 0], 0.0)

    grad = np.zeros_like(scores_arr)
    # d/d(target) = p_target - 1
    np.add.at(grad, (rows[active], safe_t[active]), probs[active, 0] - 1.0)
    if idx.shape[1]:
        valid_r = active[:, None] & (idx >= 0)
        rr, cc = np.nonzero(valid_r)
        if rr.size:
            np.add.at(grad, (rr, idx[rr, cc]), probs[rr, cc + 1])
    return loss, grad


def exact_margin(scores, targets, valid=None):
    """Exact margin ``target - best rival`` per row (no surrogate).

    Rows without any eligible rival get ``+inf``; inactive rows get ``nan``.
    """
    scores_arr, safe_t, _, active = _prepare(scores, targets, valid)
    rows = np.arange(scores_arr.shape[0], dtype=np.intp)
    idx, rscores = select_rivals(scores_arr, targets, 1, valid)
    best = rscores[:, 0]
    tgt = scores_arr[rows, safe_t]
    out = np.full(len(tgt), np.inf)
    has_rival = idx[:, 0] >= 0
    out[has_rival] = tgt[has_rival] - best[has_rival]
    return np.where(active, out, np.nan)


def margin_accuracy(scores, targets, valid=None):
    """Fraction of active rows with a strictly positive exact margin.

    Exact ties (margin ``0.0``) count as failures. Returns ``nan`` when no row
    is active.
    """
    m = exact_margin(scores, targets, valid)
    ok = np.isfinite(m) | np.isposinf(m)
    if not np.any(ok):
        return float("nan")
    return float(np.mean(m[ok] > 0.0))


def check_gradient(scores, targets, k=1, valid=None, eps=1e-6):
    """Central finite-difference check of :func:`contrast_loss` on CPU.

    Returns the maximum absolute difference between the analytic gradient and
    the numeric one for ``loss.sum()``.
    """
    base = np.asarray(scores, dtype=np.float64).copy()
    _, grad = contrast_loss(base, targets, k, valid)
    numeric = np.zeros_like(base)
    it = np.ndindex(*base.shape)
    for pos in it:
        orig = base[pos]
        base[pos] = orig + eps
        plus = contrast_loss(base, targets, k, valid)[0].sum()
        base[pos] = orig - eps
        minus = contrast_loss(base, targets, k, valid)[0].sum()
        base[pos] = orig
        numeric[pos] = (plus - minus) / (2.0 * eps)
    return float(np.max(np.abs(numeric - grad)))
