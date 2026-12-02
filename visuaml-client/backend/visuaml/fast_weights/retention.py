"""VisuaML fast-weight retention forecast.

Compact NumPy helpers for (a) running a gated delta-rule memory forward and
(b) forecasting how much of the *current* memory survives a planned future
segment, under four references of increasing fidelity:

``scalar``            pure decay, keys ignored (upper bound when all key operators contract);
``recent_overlap``    exact key interference for the last ``window`` steps,
                      pure decay before that;
``average_operator``  one averaged operator raised to the horizon power;
``exact``             the exact offline product of per-step operators.

Memory layout: state ``S`` has shape ``(d_k, d_v)``, keys are ``(d_k,)`` and
values ``(d_v,)``.  The gated delta transition for step ``t`` is

    S_t = a_t * (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T

so the *retention* (homogeneous) part, which is what the forecasts propagate,
is ``A_t = a_t * (I - b_t k_t k_t^T)``.  Writes add new content and therefore
do not contribute to the retention of what is already stored.

Forecasts consume only a prefix of the supplied plan: elements beyond
``horizon`` are never read, and the number consumed is reported as typed
evidence.  All norms are computed in a scale-safe way (max-element factored
out) so that extreme-magnitude states do not overflow or flush to zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import frexp, ldexp
from operator import index

import numpy as np

__all__ = [
    "DTYPE",
    "EVIDENCE_DTYPE",
    "METHODS",
    "RetentionForecast",
    "scale_safe_norm",
    "scale_safe_ratio",
    "gated_delta_step",
    "gated_delta_scan",
    "forecast_scalar",
    "forecast_recent_overlap",
    "forecast_average_operator",
    "forecast_exact",
    "forecast",
]

DTYPE = np.float64

#: Typed, machine-readable evidence record for a single forecast.
EVIDENCE_DTYPE = np.dtype(
    [
        ("method", "U20"),
        ("horizon", "i8"),
        ("consumed", "i8"),
        ("available", "i8"),
        ("window", "i8"),
        ("retention", "f8"),
        ("norm_initial", "f8"),
        ("norm_final", "f8"),
    ]
)

METHODS = ("scalar", "recent_overlap", "average_operator", "exact")


# --------------------------------------------------------------------------
# scale-safe numerics
# --------------------------------------------------------------------------
def scale_safe_norm(x) -> float:
    """Frobenius norm that factors out the largest magnitude first.

    Avoids overflow for very large entries and underflow for very small ones.
    Empty inputs give ``0.0``; non-finite inputs propagate ``inf``/``nan``.
    """
    a = np.asarray(x, dtype=DTYPE)
    if a.size == 0:
        return 0.0
    m = float(np.max(np.abs(a)))
    if not np.isfinite(m):
        return float("nan") if np.isnan(m) else float("inf")
    if m == 0.0:
        return 0.0
    return m * float(np.sqrt(np.sum(np.square(a / m), dtype=DTYPE)))


def scale_safe_ratio(numerator: float, denominator: float) -> float:
    """``numerator / denominator`` with a defined answer at zero denominator."""
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else float("inf")
    return float(numerator) / float(denominator)


# --------------------------------------------------------------------------
# validation / prefix helpers
# --------------------------------------------------------------------------
def _coerce_state(state) -> np.ndarray:
    s = np.asarray(state, dtype=DTYPE)
    if s.ndim != 2 or not np.isfinite(s).all():
        raise ValueError("state must be a finite two-dimensional (d_k, d_v) array")
    return s


def _coerce_keys(keys, d_k: int) -> np.ndarray:
    k = np.asarray(keys)
    if k.ndim != 2:
        raise ValueError(f"keys must be 2-D (n, d_k); got shape {k.shape}")
    if k.shape[1] != d_k:
        raise ValueError(f"keys have d_k={k.shape[1]}, state has d_k={d_k}")
    return k


def _coerce_gate(gate, n: int, name: str) -> np.ndarray:
    """Broadcast a scalar gate to length ``n`` or take the first ``n`` entries."""
    raw = np.asarray(gate)
    if raw.ndim == 0:
        g = np.full(n, float(raw), dtype=DTYPE) if n else np.empty(0, dtype=DTYPE)
    elif raw.ndim == 1 and raw.shape[0] >= n:
        g = np.asarray(raw[:n], dtype=DTYPE)
    else:
        raise ValueError(
            f"{name} must be scalar or supply at least {n} one-dimensional entries"
        )
    if not ((g >= 0) & (g <= 1)).all():
        raise ValueError(
            f"{name} must contain only finite values in [0, 1] on the consumed prefix"
        )
    return g


def _scale_by_decays(state, decays):
    # Apply the product to a potentially large state without prematurely
    # rounding a tiny, but influential, scalar product down to zero.
    mantissa, exponent = 0.5, 1
    for decay in decays:
        factor, shift = frexp(float(decay))
        mantissa, delta = frexp(mantissa * factor)
        exponent += shift + delta
        if mantissa == 0:
            return np.zeros_like(state)
    return np.ldexp(state * mantissa, exponent)


def _state_retention(initial, final):
    base = float(np.max(np.abs(initial), initial=0))
    current = float(np.max(np.abs(final), initial=0))
    if base == 0 or current == 0:
        return scale_safe_ratio(current, base)
    if not np.isfinite(current):
        return current
    left, left_power = frexp(current)
    right, right_power = frexp(base)
    ratio = (
        left
        * np.linalg.norm(final / current)
        / (right * np.linalg.norm(initial / base))
    )
    try:
        return ldexp(float(ratio), left_power - right_power)
    except OverflowError:
        return float("inf")


def _resolve_horizon(horizon: int | None, available: int) -> int:
    if horizon is None:
        return available
    h = index(horizon)
    if h < 0:
        raise ValueError(f"horizon must be non-negative; got {h}")
    if h > available:
        raise ValueError(f"horizon {h} exceeds {available} planned steps")
    return h


def _unit_keys(keys: np.ndarray, normalize: bool) -> np.ndarray:
    """Optionally L2-normalise keys (scale-safely); zero rows stay zero."""
    keys = np.asarray(keys, dtype=DTYPE)
    if not np.isfinite(keys).all():
        raise ValueError("consumed keys must be finite")
    if not normalize or keys.size == 0:
        return keys
    scale = np.max(np.abs(keys), axis=1, keepdims=True)
    reduced = keys / np.where(scale > 0, scale, 1)
    norm = np.sqrt(np.sum(np.square(reduced), axis=1, keepdims=True))
    return reduced / np.where(norm > 0, norm, 1)


# --------------------------------------------------------------------------
# typed result
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RetentionForecast:
    """Forecast state plus the typed evidence that produced it."""

    state: np.ndarray
    method: str
    horizon: int
    consumed: int
    available: int
    window: int
    norm_initial: float
    norm_final: float
    retention: float

    def evidence(self) -> np.ndarray:
        """0-d structured array with :data:`EVIDENCE_DTYPE` fields."""
        rec = np.zeros((), dtype=EVIDENCE_DTYPE)
        rec["method"] = self.method
        rec["horizon"] = self.horizon
        rec["consumed"] = self.consumed
        rec["available"] = self.available
        rec["window"] = self.window
        rec["retention"] = self.retention
        rec["norm_initial"] = self.norm_initial
        rec["norm_final"] = self.norm_final
        return rec


def _result(
    initial: np.ndarray,
    final: np.ndarray,
    method: str,
    horizon: int,
    consumed: int,
    available: int,
    window: int,
) -> RetentionForecast:
    n0 = scale_safe_norm(initial)
    n1 = scale_safe_norm(final)
    return RetentionForecast(
        state=final,
        method=method,
        horizon=horizon,
        consumed=consumed,
        available=available,
        window=window,
        norm_initial=n0,
        norm_final=n1,
        retention=_state_retention(initial, final),
    )


# --------------------------------------------------------------------------
# forward transitions
# --------------------------------------------------------------------------
def gated_delta_step(state, key, value, decay=1.0, beta=1.0) -> np.ndarray:
    """One gated delta-rule update; returns a new ``(d_k, d_v)`` array."""
    s = _coerce_state(state)
    k = np.asarray(key, dtype=DTYPE).reshape(-1)
    v = np.asarray(value, dtype=DTYPE).reshape(-1)
    if k.shape[0] != s.shape[0] or v.shape[0] != s.shape[1]:
        raise ValueError(
            f"key/value shapes {k.shape}/{v.shape} do not match state {s.shape}"
        )
    if not np.isfinite(k).all() or not np.isfinite(v).all():
        raise ValueError("effective keys and values must be finite")
    a = float(decay)
    b = float(beta)
    if not (0 <= a <= 1 and 0 <= b <= 1):
        raise ValueError("decay and beta must be finite and in [0, 1]")
    return a * s + np.outer(k, b * (v - a * (s.T @ k)))


def gated_delta_scan(
    state, keys, values, decays=1.0, betas=1.0, *, return_trace: bool = False
):
    """Run :func:`gated_delta_step` over a whole sequence.

    Returns the final state, or ``(final, trace)`` with the per-step states
    stacked as ``(n, d_k, d_v)`` when ``return_trace`` is set.
    """
    s = _coerce_state(state)
    k = _coerce_keys(keys, s.shape[0])
    v = np.asarray(values, dtype=DTYPE)
    if v.ndim != 2 or v.shape != (k.shape[0], s.shape[1]):
        raise ValueError(
            f"values must have shape {(k.shape[0], s.shape[1])}; got {v.shape}"
        )
    n = k.shape[0]
    a = _coerce_gate(decays, n, "decays")
    b = _coerce_gate(betas, n, "betas")
    trace = np.empty((n,) + s.shape, dtype=DTYPE) if return_trace else None
    for t in range(n):
        s = gated_delta_step(s, k[t], v[t], a[t], b[t])
        if trace is not None:
            trace[t] = s
    return (s, trace) if return_trace else s


def _apply_retention(state: np.ndarray, key: np.ndarray, decay: float, beta: float):
    """Homogeneous operator ``a * (I - b k k^T)`` applied to ``state``."""
    return decay * (state - beta * np.outer(key, key @ state))


# --------------------------------------------------------------------------
# forecasts (each consumes only the first ``horizon`` planned steps)
# --------------------------------------------------------------------------
def forecast_scalar(
    state, decays=1.0, betas=1.0, horizon: int | None = None
) -> RetentionForecast:
    """Keys ignored: retention is the product of the prefix decays."""
    s = _coerce_state(state)
    arr = np.asarray(decays)
    if arr.ndim == 1:
        available = int(arr.shape[0])
    else:  # scalar decay: the plan is however long the caller asked for
        available = 0 if horizon is None else index(horizon)
    h = _resolve_horizon(horizon, available)
    a = _coerce_gate(decays, h, "decays")
    return _result(s, _scale_by_decays(s, a), "scalar", h, h, available, -1)


def forecast_recent_overlap(
    state,
    keys,
    decays=1.0,
    betas=1.0,
    horizon: int | None = None,
    window: int = 1,
    *,
    normalize_keys: bool = False,
) -> RetentionForecast:
    """Exact interference for the last ``window`` prefix steps, decay before.

    With ``window >= horizon`` this coincides with :func:`forecast_exact`.
    """
    s = _coerce_state(state)
    k_all = _coerce_keys(keys, s.shape[0])
    available = k_all.shape[0]
    h = _resolve_horizon(horizon, available)
    window = index(window)
    if window < 0:
        raise ValueError(f"window must be non-negative; got {window}")
    w = min(window, h)
    a = _coerce_gate(decays, h, "decays")
    b = _coerce_gate(betas, h, "betas")
    k = _unit_keys(k_all[:h], normalize_keys)
    out = s
    if h - w:
        out = _scale_by_decays(out, a[: h - w])
    for t in range(h - w, h):
        out = _apply_retention(out, k[t], float(a[t]), float(b[t]))
    return _result(s, out, "recent_overlap", h, h, available, w)


def forecast_average_operator(
    state,
    keys,
    decays=1.0,
    betas=1.0,
    horizon: int | None = None,
    *,
    normalize_keys: bool = False,
) -> RetentionForecast:
    """Raise the mean interference operator to the horizon, preserving decay.

    The average is over the weighted key Gram matrices, then the original
    product of decays is applied. Opposite or differently ordered writes can
    still make this approximation differ from the exact reference.
    """
    s = _coerce_state(state)
    k_all = _coerce_keys(keys, s.shape[0])
    available = k_all.shape[0]
    h = _resolve_horizon(horizon, available)
    if h == 0:
        return _result(s, s, "average_operator", 0, 0, available, -1)
    a = _coerce_gate(decays, h, "decays")
    b = _coerce_gate(betas, h, "betas")
    k = _unit_keys(k_all[:h], normalize_keys)
    if np.any(a == 0):
        return _result(s, np.zeros_like(s), "average_operator", h, h, available, -1)
    gram = (k.T @ (b[:, None] * k)) / h
    operator = np.eye(s.shape[0], dtype=DTYPE) - gram
    final = _scale_by_decays(np.linalg.matrix_power(operator, h) @ s, a)
    return _result(s, final, "average_operator", h, h, available, -1)


def forecast_exact(
    state,
    keys,
    decays=1.0,
    betas=1.0,
    horizon: int | None = None,
    *,
    normalize_keys: bool = False,
) -> RetentionForecast:
    """Offline reference using the supplied effective keys as-is by default.

    Pass normalize_keys=True to explicitly model a runtime that normalizes
    its keys before the gated delta update.
    """
    s = _coerce_state(state)
    k_all = _coerce_keys(keys, s.shape[0])
    available = k_all.shape[0]
    h = _resolve_horizon(horizon, available)
    a = _coerce_gate(decays, h, "decays")
    b = _coerce_gate(betas, h, "betas")
    k = _unit_keys(k_all[:h], normalize_keys)
    out = s
    for t in range(h):
        out = _apply_retention(out, k[t], float(a[t]), float(b[t]))
    return _result(s, out, "exact", h, h, available, h)


def forecast(
    method: str,
    state,
    keys=None,
    decays=1.0,
    betas=1.0,
    horizon: int | None = None,
    window: int = 1,
    *,
    normalize_keys: bool = False,
) -> RetentionForecast:
    """Dispatch to one of :data:`METHODS`."""
    if method == "scalar":
        return forecast_scalar(state, decays, betas, horizon)
    if keys is None:
        raise ValueError(f"method {method!r} requires keys")
    if method == "recent_overlap":
        return forecast_recent_overlap(
            state, keys, decays, betas, horizon, window, normalize_keys=normalize_keys
        )
    if method == "average_operator":
        return forecast_average_operator(
            state, keys, decays, betas, horizon, normalize_keys=normalize_keys
        )
    if method == "exact":
        return forecast_exact(
            state, keys, decays, betas, horizon, normalize_keys=normalize_keys
        )
    raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
