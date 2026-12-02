"""VisuaML fast-weight model operator profiles.

A typed, public portfolio of recurrent-memory sequence operators. Each entry
pairs a semantic matrix formula with an executable reference kernel, an
explicit shape contract, complexity/cost units, and scoped evidence.

Conventions (single head; query, key and value batch and time dimensions match):

    q, k : (B, T, Dk)   queries / keys
    v    : (B, T, Dv)   values
    S    : (Dk, Dv)     fast-weight state (outer-product memory)
    read : o_t = q_t @ S_t                      (row-vector convention)

NumPy is imported lazily inside the kernels, so importing this module has no
hard dependency on NumPy; only calling a built operator does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from operator import index
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Protocol

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy as np
    from numpy.typing import NDArray

    Array = NDArray[np.floating[Any]]
else:  # runtime alias keeps NumPy optional at import time
    Array = Any

__all__ = [
    "Array",
    "OperatorKind",
    "EvidenceStrength",
    "Dims",
    "Evidence",
    "ShapeContract",
    "CostModel",
    "OperatorFn",
    "OperatorProfile",
    "OPERATOR_PROFILES",
    "list_profiles",
    "get_profile",
    "build_operator",
]

OperatorKind = Literal["attention", "additive", "delta", "gated_delta", "hybrid"]
EvidenceStrength = Literal["derived", "reported", "assumed"]


def _numpy() -> Any:
    """Import NumPy on first use so module import stays dependency-free."""
    import numpy  # local import by design

    return numpy


# --------------------------------------------------------------------------- #
# Descriptive records
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Dims:
    """Problem size used to evaluate cost formulas."""

    seq_len: int
    d_k: int
    d_v: int
    window: int = 128

    def __post_init__(self) -> None:
        if self.seq_len < 0 or min(self.d_k, self.d_v, self.window) <= 0:
            raise ValueError("sequence length must be nonnegative and widths positive")

    @property
    def effective_window(self) -> int:
        return min(self.window, self.seq_len)


@dataclass(frozen=True)
class Evidence:
    """A claim plus the scope in which it is believed to hold.

    `strength` records provenance: "derived" (follows from the formula above),
    "reported" (claimed in the cited literature, not verified here) or
    "assumed" (modelling choice). No benchmark in this repository has been run
    to produce these values.
    """

    claim: str
    scope: str
    strength: EvidenceStrength
    source: str = "unverified in this module"


@dataclass(frozen=True)
class ShapeContract:
    """Input/output shapes as symbolic tuples, plus invariants."""

    inputs: Mapping[str, tuple[str, ...]]
    outputs: Mapping[str, tuple[str, ...]]
    invariants: tuple[str, ...] = ()
    symbols: Mapping[str, str] = field(
        default_factory=lambda: {
            "B": "batch",
            "T": "sequence length",
            "Dk": "key/query width",
            "Dv": "value width",
            "W": "sliding-window width",
        }
    )


@dataclass(frozen=True)
class CostModel:
    """Asymptotics and per-unit cost counters.

    Units
    -----
    flops_per_token : approximate arithmetic work per decoded token and head;
                      excludes softmax and memory movement.
    state_elements  : persistent recurrent-state elements, per head.
    cache_elements  : decode-time KV cache elements per head (0 if stateful).
    """

    time: str
    space: str
    flops_per_token: Callable[[Dims], int]
    state_elements: Callable[[Dims], int]
    cache_elements: Callable[[Dims], int]
    parallel_form: str = "sequential scan"

    def report(self, dims: Dims) -> dict[str, int | str]:
        return {
            "time": self.time,
            "space": self.space,
            "flops_per_token": int(self.flops_per_token(dims)),
            "state_elements": int(self.state_elements(dims)),
            "cache_elements": int(self.cache_elements(dims)),
        }


class OperatorFn(Protocol):
    """Callable contract shared by every built kernel."""

    def __call__(
        self,
        q: Array,
        k: Array,
        v: Array,
        /,
        **params: Any,
    ) -> tuple[Array, Array | None]:
        """Return (outputs (B, T, Dv), final state (B, Dk, Dv) or None)."""


@dataclass(frozen=True)
class OperatorProfile:
    """Everything needed to document, compare and run one operator."""

    name: str
    kind: OperatorKind
    summary: str
    recurrence: str
    readout: str
    shapes: ShapeContract
    cost: CostModel
    evidence: tuple[Evidence, ...]
    factory: Callable[[], OperatorFn]
    params: Mapping[str, str] = field(default_factory=dict)

    def build(self) -> OperatorFn:
        """Materialise the executable kernel (lazily imports NumPy)."""
        return self.factory()


# --------------------------------------------------------------------------- #
# Kernels (NumPy imported lazily inside each function)
# --------------------------------------------------------------------------- #


def _check(q: Array, k: Array, v: Array) -> tuple[int, int, int, int]:
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q, k, v must be rank-3: (B, T, D)")
    if q.shape != k.shape:
        raise ValueError(f"q {q.shape} and k {k.shape} must match")
    if v.shape[:2] != q.shape[:2]:
        raise ValueError(f"v {v.shape} must share (B, T) with q {q.shape}")
    b, t, d_k = q.shape
    if min(d_k, v.shape[-1]) <= 0:
        raise ValueError("key and value widths must be positive")
    return b, t, d_k, v.shape[-1]


def _initial_state(np: Any, state: Array | None, dims: tuple[int, int, int]) -> Array:
    if state is None:
        return np.zeros(dims)
    sample = np.asarray(state, dtype=float)
    if sample.shape != dims:
        raise ValueError(f"state must have shape {dims}; found {sample.shape}")
    return sample


def _as_gate(np: Any, value: Any, b: int, t: int) -> Array:
    """Broadcast a scalar or (B, T) array into a (B, T) gate."""
    gate = np.asarray(value, dtype=float)
    if gate.ndim == 0:
        gate = np.full((b, t), float(gate))
    broadcast = np.broadcast_to(gate, (b, t))
    if not np.isfinite(broadcast).all():
        raise ValueError("gate must be finite")
    return broadcast


def _make_attention() -> OperatorFn:
    def attention(
        q: Array, k: Array, v: Array, /, *, scale: float | None = None,
        window: int | None = None, **_: Any,
    ) -> tuple[Array, None]:
        np = _numpy()
        b, t, d_k, d_v = _check(q, k, v)
        s = (1.0 / np.sqrt(d_k)) if scale is None else float(scale)
        if not np.isfinite(s):
            raise ValueError("scale must be finite")
        if window is not None:
            window = index(window)
            if window < 1:
                raise ValueError("window must be positive")
        out = np.empty((b, t, d_v))
        for end in range(1, t + 1):
            start = 0 if window is None else max(0, end - window)
            keys = k[:, start:end]
            values = v[:, start:end]
            scores = np.einsum("bd,bsd->bs", s * q[:, end - 1], keys)
            scores -= scores.max(axis=-1, keepdims=True)
            weights = np.exp(scores)
            weights /= weights.sum(axis=-1, keepdims=True)
            out[:, end - 1] = np.einsum("bs,bsd->bd", weights, values)
        return out, None

    return attention


def _make_additive() -> OperatorFn:
    def additive(
        q: Array, k: Array, v: Array, /, *, state: Array | None = None, **_: Any
    ) -> tuple[Array, Array]:
        np = _numpy()
        b, t, d_k, d_v = _check(q, k, v)
        s = _initial_state(np, state, (b, d_k, d_v))
        out = np.empty((b, t, d_v))
        for i in range(t):
            s = s + np.einsum("bd,be->bde", k[:, i], v[:, i])
            out[:, i] = np.einsum("bd,bde->be", q[:, i], s)
        return out, s

    return additive


def _make_delta() -> OperatorFn:
    def delta(
        q: Array, k: Array, v: Array, /, *, beta: Any = 1.0,
        state: Array | None = None, **_: Any,
    ) -> tuple[Array, Array]:
        np = _numpy()
        b, t, d_k, d_v = _check(q, k, v)
        s = _initial_state(np, state, (b, d_k, d_v))
        bet = _as_gate(np, beta, b, t)
        out = np.empty((b, t, d_v))
        for i in range(t):
            k_i, v_i = k[:, i], v[:, i]
            pred = np.einsum("bd,bde->be", k_i, s)
            err = (v_i - pred) * bet[:, i, None]
            s = s + np.einsum("bd,be->bde", k_i, err)
            out[:, i] = np.einsum("bd,bde->be", q[:, i], s)
        return out, s

    return delta


def _make_gated_delta() -> OperatorFn:
    def gated_delta(
        q: Array, k: Array, v: Array, /, *, alpha: Any = 0.99, beta: Any = 1.0,
        state: Array | None = None, **_: Any,
    ) -> tuple[Array, Array]:
        np = _numpy()
        b, t, d_k, d_v = _check(q, k, v)
        s = _initial_state(np, state, (b, d_k, d_v))
        alp, bet = _as_gate(np, alpha, b, t), _as_gate(np, beta, b, t)
        if np.any((alp <= 0) | (alp > 1)):
            raise ValueError("alpha must lie in (0, 1]")
        out = np.empty((b, t, d_v))
        for i in range(t):
            k_i = k[:, i]
            s = s * alp[:, i, None, None]
            pred = np.einsum("bd,bde->be", k_i, s)
            err = (v[:, i] - pred) * bet[:, i, None]
            s = s + np.einsum("bd,be->bde", k_i, err)
            out[:, i] = np.einsum("bd,bde->be", q[:, i], s)
        return out, s

    return gated_delta


def _make_hybrid() -> OperatorFn:
    def hybrid(
        q: Array, k: Array, v: Array, /, *, window: int = 128, mix: Any = 0.5,
        alpha: Any = 0.99, beta: Any = 1.0, state: Array | None = None, **_: Any,
    ) -> tuple[Array, Array]:
        np = _numpy()
        b, t, _d_k, _d_v = _check(q, k, v)
        local, _ = _make_attention()(q, k, v, window=window)
        global_out, s = _make_gated_delta()(q, k, v, alpha=alpha, beta=beta, state=state)
        m = _as_gate(np, mix, b, t)[..., None]
        if np.any((m < 0) | (m > 1)):
            raise ValueError("mix must lie in [0, 1]")
        return m * local + (1.0 - m) * global_out, s

    return hybrid


# --------------------------------------------------------------------------- #
# Portfolio
# --------------------------------------------------------------------------- #

_SEQ_IO = ShapeContract(
    inputs={"q": ("B", "T", "Dk"), "k": ("B", "T", "Dk"), "v": ("B", "T", "Dv")},
    outputs={"out": ("B", "T", "Dv"), "state": ("B", "Dk", "Dv")},
    invariants=("q.shape == k.shape", "v.shape[:2] == q.shape[:2]", "causal: o_t depends on indices <= t"),
)

_ATTN_IO = ShapeContract(
    inputs={"q": ("B", "T", "Dk"), "k": ("B", "T", "Dk"), "v": ("B", "T", "Dv")},
    outputs={"out": ("B", "T", "Dv"), "state": ("None",)},
    invariants=("q.shape == k.shape", "v.shape[:2] == q.shape[:2]", "rows of the causal attention matrix sum to 1"),
)

OPERATOR_PROFILES: Mapping[str, OperatorProfile] = MappingProxyType({
    "attention": OperatorProfile(
        name="attention",
        kind="attention",
        summary="Causal softmax attention over the available sequence or requested window.",
        recurrence="no compressed state; A = softmax(mask(Q Kᵀ / √Dk))",
        readout="O = A V",
        shapes=_ATTN_IO,
        cost=CostModel(
            time="O(T² · (Dk + Dv))",
            space="O(T · (Dk + Dv)) decode cache",
            flops_per_token=lambda d: 2 * d.seq_len * (d.d_k + d.d_v),
            state_elements=lambda d: 0,
            cache_elements=lambda d: d.seq_len * (d.d_k + d.d_v),
            parallel_form="fully parallel over T",
        ),
        evidence=(
            Evidence("Memory and per-token cost grow linearly with context length.",
                     "autoregressive decoding with a full KV cache", "derived"),
            Evidence("A strictly highest-scoring key dominates as the inverse temperature grows.",
                     "unique maximum among the available keys", "derived"),
        ),
        factory=_make_attention,
        params={"scale": "softmax temperature, default 1/√Dk", "window": "optional sliding-window width"},
    ),
    "additive": OperatorProfile(
        name="additive",
        kind="additive",
        summary="Hebbian outer-product memory (linear attention); write-only accumulation.",
        recurrence="S_t = S_{t-1} + k_tᵀ v_t",
        readout="o_t = q_t S_t",
        shapes=_SEQ_IO,
        cost=CostModel(
            time="O(T · Dk · Dv)",
            space="O(Dk · Dv)",
            flops_per_token=lambda d: 4 * d.d_k * d.d_v,
            state_elements=lambda d: d.d_k * d.d_v,
            cache_elements=lambda d: 0,
            parallel_form="chunkwise-parallel scan (associative)",
        ),
        evidence=(
            Evidence("Constant memory and constant per-token cost during decoding.",
                     "any T; state size fixed at Dk·Dv", "derived"),
            Evidence("Capacity saturates: non-orthogonal keys cause retrieval interference.",
                     "more written key directions than Dk", "derived"),
            Evidence("Underperforms softmax attention on associative-recall probes.",
                     "synthetic recall benchmarks in the linear-attention literature", "reported"),
        ),
        factory=_make_additive,
        params={"state": "optional initial (B, Dk, Dv) state"},
    ),
    "delta": OperatorProfile(
        name="delta",
        kind="delta",
        summary="Delta-rule memory: writes the prediction error instead of the raw value.",
        recurrence="S_t = (I − β_t k_tᵀ k_t) S_{t-1} + β_t k_tᵀ v_t",
        readout="o_t = q_t S_t",
        shapes=_SEQ_IO,
        cost=CostModel(
            time="O(T · Dk · Dv)",
            space="O(Dk · Dv)",
            flops_per_token=lambda d: 6 * d.d_k * d.d_v,
            state_elements=lambda d: d.d_k * d.d_v,
            cache_elements=lambda d: 0,
            parallel_form="chunkwise WY-style scan",
        ),
        evidence=(
            Evidence("With β_t = 1 and unit-norm k_t, re-reading k_t returns v_t exactly (overwrite).",
                     "‖k_t‖ = 1, single key per step", "derived"),
            Evidence("Reduces interference versus purely additive writes on recall tasks.",
                     "key-value recall probes reported for delta-rule linear RNNs", "reported"),
            Evidence("The homogeneous rank-one correction is nonexpansive in the Euclidean norm.",
                     "0 ≤ β_t ≤ 2/‖k_t‖²", "derived"),
        ),
        factory=_make_delta,
        params={"beta": "write rate, scalar or (B, T)", "state": "optional initial state"},
    ),
    "gated_delta": OperatorProfile(
        name="gated_delta",
        kind="gated_delta",
        summary="Delta rule with a decay gate; adds controllable forgetting.",
        recurrence="S_t = α_t (I − β_t k_tᵀ k_t) S_{t-1} + β_t k_tᵀ v_t",
        readout="o_t = q_t S_t",
        shapes=_SEQ_IO,
        cost=CostModel(
            time="O(T · Dk · Dv)",
            space="O(Dk · Dv)",
            flops_per_token=lambda d: 7 * d.d_k * d.d_v,
            state_elements=lambda d: d.d_k * d.d_v,
            cache_elements=lambda d: 0,
            parallel_form="chunkwise scan with cumulative decay",
        ),
        evidence=(
            Evidence("α_t = 1 recovers the delta rule.",
                     "limit cases of the recurrence", "derived"),
            Evidence("Memory half-life of a stale write is ln(2)/(−ln α) steps.",
                     "constant α ∈ (0, 1), no further writes to that direction", "derived"),
            Evidence("Gating improves length extrapolation and state reuse versus ungated delta.",
                     "claims reported for gated linear-RNN variants", "reported"),
        ),
        factory=_make_gated_delta,
        params={"alpha": "decay gate in (0, 1]", "beta": "write rate", "state": "optional initial state"},
    ),
    "hybrid": OperatorProfile(
        name="hybrid",
        kind="hybrid",
        summary="Sliding-window attention blended with a gated-delta global memory.",
        recurrence="S_t as in gated_delta; local branch attends to the last W tokens",
        readout="o_t = m_t · attn_W(q_t) + (1 − m_t) · q_t S_t",
        shapes=_SEQ_IO,
        cost=CostModel(
            time="O(T · (W · (Dk + Dv) + Dk · Dv))",
            space="O(W · (Dk + Dv) + Dk · Dv) decode cache and state",
            flops_per_token=lambda d: 2 * d.effective_window * (d.d_k + d.d_v) + 7 * d.d_k * d.d_v,
            state_elements=lambda d: d.d_k * d.d_v,
            cache_elements=lambda d: d.effective_window * (d.d_k + d.d_v),
            parallel_form="parallel local block + chunkwise global scan",
        ),
        evidence=(
            Evidence("Per-token cost is constant in T once W is fixed.",
                     "W ≪ T, window cache evicted beyond W", "derived"),
            Evidence("The local branch mixes the last W values; earlier inputs reach the recurrent branch.",
                     "t >= W − 1 and a nonzero recurrent mix", "derived"),
            Evidence("Mixing local attention with a recurrent memory trades quality against cache size favourably.",
                     "architecture-level claim for hybrid models; no measurement here", "reported"),
            Evidence("mix is a fixed blend weight, not a learned router.",
                     "this reference implementation only", "assumed"),
        ),
        factory=_make_hybrid,
        params={
            "window": "local attention width W",
            "mix": "blend weight in [0, 1], scalar or (B, T)",
            "alpha": "global decay gate",
            "beta": "global write rate",
        },
    ),
})


def list_profiles() -> tuple[str, ...]:
    """Names of every operator in the portfolio, in declaration order."""
    return tuple(OPERATOR_PROFILES)


def get_profile(name: str) -> OperatorProfile:
    """Look up one profile by name."""
    try:
        return OPERATOR_PROFILES[name]
    except KeyError:
        raise KeyError(f"unknown operator {name!r}; available: {list_profiles()}") from None


def build_operator(name: str) -> OperatorFn:
    """Build the executable kernel for `name` (lazily imports NumPy)."""
    return get_profile(name).build()
