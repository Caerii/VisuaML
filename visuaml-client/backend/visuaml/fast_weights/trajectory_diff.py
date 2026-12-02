"""VisuaML fast-weight trace diff.

Model-agnostic, CPU-only (pure stdlib) comparison of a *clean* and a
*perturbed* recurrent trajectory.

A trajectory is ``h_{t+1} = F_t(Q(h_t))`` where

* ``h_0``   is the boundary (initial / injected) state,
* ``F_t``   is the step operator (for fast-weight models it may itself be
  generated from the state; it is treated here as an opaque callable),
* ``Q``     is the optional cache quantizer applied to the state that is
  carried across the step.

Four independent sources of divergence are attributed separately:

``boundary``    perturbed ``h_0`` replayed through the *clean* operators,
``operators``   clean ``h_0`` replayed through the *perturbed* operators,
``cache``       clean ``h_0`` and clean operators with the quantized cache,
``residual``    whatever the three single-factor runs do not explain
                (non-linear interaction + computational noise).

The attribution is "leave-one-in": each term is the effect of switching on
exactly one factor, the residual closes the books exactly, so

    total = boundary + operators + cache + residual   (as vectors).

Additionally :func:`recurrence_witness` re-derives the recurrence explicitly
and independently of the attribution path, so a reported diff can be trusted
to describe an actual step-by-step recurrence.

States may be real scalars, nested lists or tuples, and CPU NumPy arrays.
Callables receive a private copy of their state. The final residual combines
interactions and discrepancies, so its norm is not a standalone measurement
of computational noise.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from operator import index
from typing import Any

State = Any
Operator = Callable[[State], State]
Cache = Callable[[State, int], State]

__all__ = [
    "quantize",
    "make_cache_quantizer",
    "simulate",
    "state_deltas",
    "recurrence_witness",
    "analyze_trace",
    "StepDiff",
    "Attribution",
    "Witness",
    "TraceDiffReport",
]


# --------------------------------------------------------------- structure --


def _listify(x: Any) -> Any:
    if not isinstance(x, (list, tuple)) and hasattr(x, "tolist"):
        return x.tolist()
    return x


def _flatten(x: Any, out: list[float] | None = None) -> list[float]:
    """Flatten a nested state into a list of floats."""
    if out is None:
        out = []
    x = _listify(x)
    if isinstance(x, (list, tuple)):
        for v in x:
            _flatten(v, out)
    elif isinstance(x, bool):
        raise TypeError("booleans are not valid state leaves")
    elif isinstance(x, (int, float)):
        value = float(x)
        if not math.isfinite(value):
            raise ValueError("state leaves must be finite")
        out.append(value)
    else:
        raise TypeError("unsupported state leaf of type %r" % type(x).__name__)
    return out


def _spec(x: Any) -> Any:
    x = _listify(x)
    if isinstance(x, (list, tuple)):
        return [_spec(v) for v in x]
    return None


def _unflatten(flat: Sequence[float], spec: Any, i: int):
    if spec is None:
        return flat[i], i + 1
    out = []
    for s in spec:
        v, i = _unflatten(flat, s, i)
        out.append(v)
    return out, i


def _rebuild(flat: Sequence[float], spec: Any) -> State:
    v, i = _unflatten(flat, spec, 0)
    if i != len(flat):
        raise ValueError("state spec does not match flat length")
    return v


def _rebuild_like(flat, original):
    if isinstance(original, tuple):
        plain = _rebuild(flat, _spec(original))
        return tuple(
            _rebuild_like(_flatten(value), sample)
            for value, sample in zip(plain, original, strict=True)
        )
    if isinstance(original, list):
        plain = _rebuild(flat, _spec(original))
        return [
            _rebuild_like(_flatten(value), sample)
            for value, sample in zip(plain, original, strict=True)
        ]
    if type(original).__module__.startswith("numpy") and hasattr(original, "shape"):
        import numpy as np

        dtype = original.dtype if original.dtype.kind == "f" else np.float64
        return np.asarray(flat, dtype=dtype).reshape(original.shape)
    return _rebuild(flat, _spec(original))


def _call(function, state, *args):
    return deepcopy(function(deepcopy(state), *args))


def _pair(a: State, b: State) -> tuple[list[float], list[float]]:
    fa, fb = _flatten(a), _flatten(b)
    if _spec(a) != _spec(b):
        raise ValueError("state shapes do not match")
    return fa, fb


def _sub(a: State, b: State) -> list[float]:
    fa, fb = _pair(a, b)
    return [x - y for x, y in zip(fa, fb)]


def _vsum(vectors: Sequence[Sequence[float]]) -> list[float]:
    if not vectors:
        return []
    n = len(vectors[0])
    out = [0.0] * n
    for v in vectors:
        if len(v) != n:
            raise ValueError("vector length mismatch in sum")
        for i, x in enumerate(v):
            out[i] += x
    return out


def l2(v: Sequence[float]) -> float:
    return math.hypot(*v)


def linf(v: Sequence[float]) -> float:
    return max((abs(x) for x in v), default=0.0)


# ------------------------------------------------------------ quantization --


def _quantize_flat(flat: Sequence[float], bits: int, mode: str) -> list[float]:
    bits = index(bits)
    if not 1 <= bits <= 31 or (mode == "symmetric" and bits < 2):
        raise ValueError("invalid quantizer bit width")
    if mode not in ("affine", "symmetric"):
        raise ValueError(f"unknown quantization mode {mode!r}")
    if not flat:
        return []
    if mode == "affine":
        levels = (1 << bits) - 1
        lo, hi = min(flat), max(flat)
        unit = max(abs(lo), abs(hi))
        if lo == hi:
            return list(flat)
        low, high = lo / unit, hi / unit
        scale = (high - low) / levels
        result = []
        for x in flat:
            q = min(levels, max(0, round((x / unit - low) / scale)))
            decoded = min(high, max(low, low + q * scale))
            result.append(unit * decoded)
        return result
    if mode == "symmetric":
        levels = (1 << (bits - 1)) - 1
        amax = max(abs(x) for x in flat)
        scale = amax / levels if levels else 0.0
        if scale <= 0.0:
            return list(flat)
        return [max(-levels, min(levels, round(x / scale))) * scale for x in flat]
    raise ValueError("unknown quantization mode %r" % (mode,))


def quantize(state: State, bits: int = 8, mode: str = "affine") -> State:
    """Fake-quantize a state (round-trip quantize/dequantize), shape preserved."""
    return _rebuild_like(_quantize_flat(_flatten(state), bits, mode), state)


def make_cache_quantizer(bits: int = 8, mode: str = "affine") -> Cache:
    """Build a cache hook ``(state, step) -> state`` applying fake quantization."""

    def _cache(state: State, step: int) -> State:  # noqa: ARG001 - step unused
        return quantize(state, bits, mode)

    return _cache


# -------------------------------------------------------------- simulation --


def simulate(
    h0: State, ops: Sequence[Operator], cache: Cache | None = None
) -> list[State]:
    """Roll out ``h_{t+1} = op_t(cache(h_t, t))`` and return ``[h_0 ... h_T]``."""
    states = [deepcopy(h0)]
    h = states[0]
    for t, op in enumerate(ops):
        carried = _call(cache, h, t) if cache is not None else h
        h = _call(op, carried)
        states.append(h)
    return states


def state_deltas(
    clean_states: Sequence[State], perturbed_states: Sequence[State]
) -> list[list[float]]:
    """Per-step difference vectors ``h~_t - h_t`` for two recorded trajectories."""
    if len(clean_states) != len(perturbed_states):
        raise ValueError("trajectories have different lengths")
    return [_sub(p, c) for c, p in zip(clean_states, perturbed_states)]


# ----------------------------------------------------------------- witness --


@dataclass
class Witness:
    """Independent evidence that recorded states obey an explicit recurrence."""

    ok: bool
    horizon: int
    tolerance: float
    step_errors: list[float] = field(default_factory=list)
    max_step_error: float = 0.0
    telescoping_error: float = 0.0
    state_dependence: list[float] = field(default_factory=list)
    degenerate_steps: list[int] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            "recurrence witness: %s (T=%d, tol=%.3g)"
            % ("PASS" if self.ok else "FAIL", self.horizon, self.tolerance),
            "  max |h_{t+1} - F_t(h_t)|_2 = %.6g" % self.max_step_error,
            "  telescoping identity error = %.6g" % self.telescoping_error,
        ]
        if self.degenerate_steps:
            lines.append(
                "  unchanged under the chosen perturbation: %s"
                % (self.degenerate_steps,)
            )
        return "\n".join(lines)


def recurrence_witness(
    states: Sequence[State],
    ops: Sequence[Operator],
    cache: Cache | None = None,
    tol: float = 1e-9,
    probe: float = 1e-3,
) -> Witness:
    """Re-derive the recurrence from scratch and certify the recorded states.

    This deliberately does not reuse any attribution machinery.  Three
    independent checks are performed:

    1. *Explicit step check* - each recorded ``h_{t+1}`` is recomputed as
       ``F_t(cache(h_t, t))`` from the recorded predecessor only.
    2. *Telescoping identity* - ``sum_t (h_{t+1} - h_t)`` must equal
       ``h_T - h_0``, recomputed from the recorded states alone.
    3. *State-dependence probe* - each operator is re-applied to a
       deterministically jittered predecessor; a step whose output does not
       move is flagged as unchanged under this probe. This alone does not
       prove that the operator is state-independent.
    """
    if not math.isfinite(tol) or tol < 0 or not math.isfinite(probe) or probe <= 0:
        raise ValueError("tolerance must be nonnegative and probe must be positive")
    if len(states) != len(ops) + 1:
        raise ValueError("expected len(states) == len(ops) + 1")

    step_errors: list[float] = []
    dependence: list[float] = []
    degenerate: list[int] = []
    for t, op in enumerate(ops):
        prev = states[t]
        carried = _call(cache, prev, t) if cache is not None else prev
        original = _call(op, carried)
        step_errors.append(l2(_sub(original, states[t + 1])))

        flat = _flatten(carried)
        scale = probe * (1.0 + linf(flat))
        jittered = _rebuild_like(
            [x + scale * (1.0 if i % 2 == 0 else -1.0) for i, x in enumerate(flat)],
            carried,
        )
        moved = l2(_sub(_call(op, jittered), original))
        dependence.append(moved)
        if moved <= tol:
            degenerate.append(t)

    if len(states) >= 2:
        increments = [_sub(states[t + 1], states[t]) for t in range(len(states) - 1)]
        telescoping = l2(
            _sub(
                _rebuild(_vsum(increments), _spec(states[0])),
                _rebuild(_sub(states[-1], states[0]), _spec(states[0])),
            )
        )
    else:
        telescoping = 0.0

    max_err = max(step_errors, default=0.0)
    return Witness(
        ok=(max_err <= tol and telescoping <= tol),
        horizon=len(ops),
        tolerance=tol,
        step_errors=step_errors,
        max_step_error=max_err,
        telescoping_error=telescoping,
        state_dependence=dependence,
        degenerate_steps=degenerate,
    )


# ------------------------------------------------------------- attribution --


@dataclass
class StepDiff:
    """Exact one-step, three-way split of the divergence produced at step t."""

    step: int
    delta_in: float
    delta_out: float
    gain: float | None
    propagated: float
    cache_quantization: float
    operator_change: float
    split_error: float


@dataclass
class Attribution:
    """Final-state attribution; the four terms sum to ``total`` as vectors."""

    total: float
    boundary: float
    operators: float
    cache_quantization: float
    residual: float
    total_linf: float
    clean_scale: float
    shares: dict[str, float]
    vectors: dict[str, list[float]] = field(repr=False, default_factory=dict)

    @property
    def relative(self) -> float:
        return self.total / self.clean_scale if self.clean_scale > 0 else float("inf")


@dataclass
class TraceDiffReport:
    horizon: int
    final: Attribution
    per_step: list[StepDiff]
    delta_norms: list[float]
    witness_clean: Witness
    witness_perturbed: Witness
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        a = self.final
        lines = [
            "trace diff over T=%d steps" % self.horizon,
            "  total final divergence : %.6g (linf %.6g, rel %.4g)"
            % (a.total, a.total_linf, a.relative),
            "  boundary state change  : %.6g (%.1f%%)"
            % (a.boundary, 100 * a.shares["boundary"]),
            "  future operator change : %.6g (%.1f%%)"
            % (a.operators, 100 * a.shares["operators"]),
            "  cache quantization     : %.6g (%.1f%%)"
            % (a.cache_quantization, 100 * a.shares["cache_quantization"]),
            "  computational residual : %.6g (%.1f%%)"
            % (a.residual, 100 * a.shares["residual"]),
            "per-step divergence norms: %s" % ["%.4g" % d for d in self.delta_norms],
            self.witness_clean.summary(),
            self.witness_perturbed.summary(),
        ]
        lines.extend("note: " + n for n in self.notes)
        return "\n".join(lines)


def analyze_trace(
    clean_state0: State,
    clean_ops: Sequence[Operator],
    perturbed_state0: State | None = None,
    perturbed_ops: Sequence[Operator] | None = None,
    cache_bits: int | None = None,
    cache_mode: str = "affine",
    tol: float = 1e-9,
) -> TraceDiffReport:
    """Compare a clean and a perturbed rollout and attribute the divergence.

    The perturbed condition may differ from the clean one in the boundary
    state, in the future operators, in cache quantization, or in all three.
    Each factor is replayed in isolation on the CPU; the residual closes the
    decomposition exactly.
    """
    if perturbed_state0 is None:
        perturbed_state0 = clean_state0
    if perturbed_ops is None:
        perturbed_ops = clean_ops
    if len(perturbed_ops) != len(clean_ops):
        raise ValueError("clean and perturbed operator sequences differ in length")

    T = len(clean_ops)
    cache = (
        make_cache_quantizer(cache_bits, cache_mode) if cache_bits is not None else None
    )

    clean = simulate(clean_state0, clean_ops, None)
    full = simulate(perturbed_state0, perturbed_ops, cache)
    only_boundary = simulate(perturbed_state0, clean_ops, None)
    only_operators = simulate(clean_state0, perturbed_ops, None)
    only_cache = simulate(clean_state0, clean_ops, cache)

    ref = clean[-1]
    v_total = _sub(full[-1], ref)
    v_boundary = _sub(only_boundary[-1], ref)
    v_operators = _sub(only_operators[-1], ref)
    v_cache = _sub(only_cache[-1], ref)
    v_residual = [
        t - b - o - c for t, b, o, c in zip(v_total, v_boundary, v_operators, v_cache)
    ]

    parts = {
        "boundary": l2(v_boundary),
        "operators": l2(v_operators),
        "cache_quantization": l2(v_cache),
        "residual": l2(v_residual),
    }
    mass = math.fsum(parts.values())
    shares = {k: (v / mass if mass > 0 else 0.0) for k, v in parts.items()}

    final = Attribution(
        total=l2(v_total),
        boundary=parts["boundary"],
        operators=parts["operators"],
        cache_quantization=parts["cache_quantization"],
        residual=parts["residual"],
        total_linf=linf(v_total),
        clean_scale=l2(_flatten(ref)),
        shares=shares,
        vectors={
            "total": v_total,
            "boundary": v_boundary,
            "operators": v_operators,
            "cache_quantization": v_cache,
            "residual": v_residual,
        },
    )

    # Exact per-step split:
    #   d_{t+1} = [F_t(h~_t) - F_t(h_t)]          propagated history
    #           + [F_t(Q h~_t) - F_t(h~_t)]       cache quantization
    #           + [F~_t(Q h~_t) - F_t(Q h~_t)]    changed future operator
    per_step: list[StepDiff] = []
    deltas = [l2(_sub(p, c)) for c, p in zip(clean, full)]
    for t in range(T):
        hc, hp = clean[t], full[t]
        hq = _call(cache, hp, t) if cache is not None else hp
        base_c = _call(clean_ops[t], hc)
        base_p = _call(clean_ops[t], hp)
        base_q = _call(clean_ops[t], hq)
        pert_q = _call(perturbed_ops[t], hq)

        prop = _sub(base_p, base_c)
        quant = _sub(base_q, base_p)
        opch = _sub(pert_q, base_q)
        out = _sub(full[t + 1], clean[t + 1])
        split_err = l2([o - a - b - c for o, a, b, c in zip(out, prop, quant, opch)])
        per_step.append(
            StepDiff(
                step=t,
                delta_in=deltas[t],
                delta_out=deltas[t + 1],
                gain=(deltas[t + 1] / deltas[t]) if deltas[t] > 0 else None,
                propagated=l2(prop),
                cache_quantization=l2(quant),
                operator_change=l2(opch),
                split_error=split_err,
            )
        )

    notes: list[str] = []
    if cache is None:
        notes.append("cache quantization disabled (cache_bits not set)")
    if perturbed_ops is clean_ops:
        notes.append("operator sequences are identical objects")
    worst_split = max((s.split_error for s in per_step), default=0.0)
    if worst_split > tol:
        notes.append(
            "per-step split error %.3g exceeds tol: operators are not deterministic "
            "functions of the carried state" % worst_split
        )

    return TraceDiffReport(
        horizon=T,
        final=final,
        per_step=per_step,
        delta_norms=deltas,
        witness_clean=recurrence_witness(clean, clean_ops, None, tol),
        witness_perturbed=recurrence_witness(full, perturbed_ops, cache, tol),
        notes=notes,
    )
