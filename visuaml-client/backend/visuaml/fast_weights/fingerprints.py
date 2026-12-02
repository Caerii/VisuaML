"""VisuaML fast-weight motif fingerprints.

Builds typed, compact, CPU-only motif signatures from *verified* traces.

A signature reports, from one trace:
  * storage vs readout balance,
  * spectral retention (and tail mass),
  * interference (key cross-talk),
  * protected-head geometry,
  * a derived resource cost,
  * a normalized feature vector,
  * an orthogonal-matching (OMP) decomposition against a motif dictionary,
  * a heuristic fit score and sensitivity range.

Pure stdlib, no BLAS, no accelerator use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

__all__ = [
    "Trace",
    "TraceError",
    "MotifClass",
    "Uncertainty",
    "MotifMatch",
    "MotifSignature",
    "FEATURES",
    "MOTIF_DICTIONARY",
    "verify_trace",
    "fingerprint",
    "fingerprint_many",
]

SCHEMA = "MF1"

#: Fixed feature order; every vector in this module uses it.
FEATURES: Tuple[str, ...] = (
    "storage_share",
    "readout_share",
    "spectral_retention",
    "spectral_tail",
    "interference",
    "protected_fraction",
    "protected_geometry",
    "cost_density",
)

# Assumed sensitivity scale, not an estimated standard error.
_BASE_SE: Mapping[str, float] = {
    "storage_share": 0.06,
    "readout_share": 0.06,
    "spectral_retention": 0.08,
    "spectral_tail": 0.08,
    "interference": 0.10,
    "protected_fraction": 0.02,
    "protected_geometry": 0.05,
    "cost_density": 0.12,
}

_EPS = 1e-12


class TraceError(ValueError):
    """Raised when a trace is unverified or structurally inconsistent."""


class MotifClass(str, Enum):
    STORAGE_DOMINANT = "store"
    READOUT_DOMINANT = "read"
    BALANCED = "balanced"
    INTERFERENCE_LIMITED = "interf"
    PROTECTED_RECALL = "protect"
    DEGENERATE = "degen"


@dataclass(frozen=True)
class Trace:
    """A measured fast-weight trace. `verified` must be set by the collector."""

    name: str
    verified: bool
    write_ops: int
    read_ops: int
    write_bytes: int
    read_bytes: int
    singular_values: Tuple[float, ...]
    key_gram: Tuple[Tuple[float, ...], ...]
    heads: int
    head_dim: int
    seq_len: int
    protected_heads: Tuple[int, ...] = ()
    samples: int = 1


@dataclass(frozen=True)
class Uncertainty:
    """Heuristic fit and sensitivity, without a statistical confidence guarantee."""

    samples: int
    feature_sigma: Dict[str, float]
    residual: float
    confidence: float
    interval: Tuple[float, float]


@dataclass(frozen=True)
class MotifMatch:
    atom: str
    coefficient: float
    correlation: float


@dataclass(frozen=True)
class MotifSignature:
    schema: str
    trace: str
    motif: MotifClass
    raw: Dict[str, float]
    vector: Tuple[float, ...]
    cost_units: float
    cost_model: str
    matches: Tuple[MotifMatch, ...]
    uncertainty: Uncertainty
    token: str = field(default="")

    def as_dict(self) -> Dict[str, object]:
        return {
            "schema": self.schema,
            "trace": self.trace,
            "motif": self.motif.value,
            "raw": dict(self.raw),
            "vector": list(self.vector),
            "cost_units": self.cost_units,
            "cost_model": self.cost_model,
            "matches": [
                {"atom": m.atom, "coefficient": m.coefficient, "correlation": m.correlation}
                for m in self.matches
            ],
            "uncertainty": {
                "samples": self.uncertainty.samples,
                "feature_sigma": dict(self.uncertainty.feature_sigma),
                "residual": self.uncertainty.residual,
                "confidence": self.uncertainty.confidence,
                "interval": list(self.uncertainty.interval),
            },
            "token": self.token,
        }


# --------------------------------------------------------------------------
# tiny linear algebra (CPU, stdlib only)
# --------------------------------------------------------------------------


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def _norm(a: Sequence[float]) -> float:
    return math.sqrt(max(0.0, _dot(a, a)))


def _unit(a: Sequence[float]) -> Tuple[float, ...]:
    n = _norm(a)
    if n <= _EPS:
        return tuple(0.0 for _ in a)
    return tuple(x / n for x in a)


def _clip01(x: float) -> float:
    if x != x:  # NaN
        return 0.0
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _saturate(x: float) -> float:
    """Map [0, inf) -> [0, 1) monotonically."""
    x = max(0.0, x)
    return x / (1.0 + x)


def _solve(gram: List[List[float]], rhs: List[float], ridge: float = 1e-9) -> List[float]:
    """Gaussian elimination with partial pivoting on a ridge-stabilized system."""
    n = len(rhs)
    a = [list(row) + [rhs[i]] for i, row in enumerate(gram)]
    for i in range(n):
        a[i][i] += ridge
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) <= _EPS:
            continue
        a[col], a[pivot] = a[pivot], a[col]
        p = a[col][col]
        for row in range(col + 1, n):
            factor = a[row][col] / p
            if factor == 0.0:
                continue
            for k in range(col, n + 1):
                a[row][k] -= factor * a[col][k]
    out = [0.0] * n
    for row in range(n - 1, -1, -1):
        if abs(a[row][row]) <= _EPS:
            out[row] = 0.0
            continue
        acc = a[row][n] - math.fsum(a[row][k] * out[k] for k in range(row + 1, n))
        out[row] = acc / a[row][row]
    return out


# --------------------------------------------------------------------------
# motif dictionary (unit-normalized atoms over FEATURES)
# --------------------------------------------------------------------------


def _atom(**kw: float) -> Tuple[float, ...]:
    return _unit(tuple(float(kw.get(f, 0.0)) for f in FEATURES))


MOTIF_DICTIONARY: Dict[str, Tuple[float, ...]] = {
    "write_heavy": _atom(storage_share=1.0, cost_density=0.5, spectral_retention=0.4),
    "read_heavy": _atom(readout_share=1.0, cost_density=0.4, spectral_tail=0.3),
    "high_retention": _atom(spectral_retention=1.0, storage_share=0.3, readout_share=0.3),
    "leaky": _atom(spectral_tail=1.0, interference=0.5),
    "crosstalk": _atom(interference=1.0, spectral_tail=0.4, readout_share=0.3),
    "protected_subspace": _atom(protected_fraction=1.0, protected_geometry=0.8),
    "wide_geometry": _atom(protected_geometry=1.0, spectral_retention=0.4),
    "cost_bound": _atom(cost_density=1.0, storage_share=0.3, readout_share=0.3),
}


# --------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------


def verify_trace(trace: Trace) -> List[str]:
    """Return a list of problems; empty means the trace is usable."""
    problems: List[str] = []
    if not trace.verified:
        problems.append("trace is not marked verified")
    if trace.heads <= 0:
        problems.append("heads must be > 0")
    if trace.head_dim <= 0:
        problems.append("head_dim must be > 0")
    if trace.seq_len <= 0:
        problems.append("seq_len must be > 0")
    if trace.samples < 1:
        problems.append("samples must be >= 1")
    for fname in ("write_ops", "read_ops", "write_bytes", "read_bytes"):
        if getattr(trace, fname) < 0:
            problems.append(f"{fname} must be >= 0")
    if not trace.singular_values:
        problems.append("singular_values must be non-empty")
    elif any(s < 0.0 or not math.isfinite(s) for s in trace.singular_values):
        problems.append("singular_values must be finite and >= 0")
    if not trace.key_gram:
        problems.append("key_gram must be non-empty")
    elif any(len(row) != len(trace.key_gram) for row in trace.key_gram):
        problems.append("key_gram must be square")
    else:
        g = trace.key_gram
        if any(not math.isfinite(v) for row in g for v in row):
            problems.append("key_gram must be finite")
        elif any(g[i][i] < 0 for i in range(len(g))) or any(
            not math.isclose(g[i][j], g[j][i], rel_tol=1e-9, abs_tol=1e-12)
            for i in range(len(g)) for j in range(i)
        ):
            problems.append("key_gram must be symmetric and have nonnegative diagonals")
    if len(set(trace.protected_heads)) != len(trace.protected_heads):
        problems.append("protected_heads must be unique")
    if any(h < 0 or h >= trace.heads for h in trace.protected_heads):
        problems.append("protected_heads out of range")
    if (trace.write_ops + trace.read_ops) <= 0:
        problems.append("trace has no recorded operations")
    return problems


# --------------------------------------------------------------------------
# feature extraction
# --------------------------------------------------------------------------


def _storage_readout(trace: Trace) -> Tuple[float, float]:
    """Byte-weighted work split; falls back to op counts when bytes are absent."""
    store, read = trace.write_bytes, trace.read_bytes
    if store == read == 0:
        store, read = trace.write_ops, trace.read_ops
    total = store + read
    if total <= _EPS:
        return 0.0, 0.0
    return store / total, read / total


def _spectrum(trace: Trace) -> Tuple[float, float]:
    """Capped mean squared gain of a realized transition, and off-leading energy."""
    values = trace.singular_values
    lead = max(values)
    if lead == 0:
        return 0.0, 0.0
    energy = [(value / lead) ** 2 for value in values]
    average = math.fsum(energy) / len(energy)
    retention = min(1.0, (lead * math.sqrt(average)) ** 2) if lead < math.sqrt(len(energy)) else 1.0
    tail = 1.0 - 1.0 / math.fsum(energy)
    return retention, tail


def _interference(trace: Trace) -> float:
    """Mean |off-diagonal| of the correlation-normalized key Gram matrix."""
    g = trace.key_gram
    n = len(g)
    if n < 2:
        return 0.0
    diag = [math.sqrt(abs(g[i][i])) if abs(g[i][i]) > _EPS else 0.0 for i in range(n)]
    vals: List[float] = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            scale = diag[i] * diag[j]
            vals.append(_clip01(abs(g[i][j]) / scale) if scale > _EPS else 0.0)
    return _clip01(math.fsum(vals) / len(vals))


def _protected_geometry(trace: Trace) -> Tuple[float, float]:
    """(fraction of heads protected, protected-dimension vs sequence budget)."""
    fraction = _clip01(len(trace.protected_heads) / float(trace.heads))
    protected_dim = len(trace.protected_heads) * trace.head_dim
    geometry = _clip01(protected_dim / float(trace.seq_len * trace.head_dim))
    return fraction, geometry


def _cost(trace: Trace) -> Tuple[float, float, str]:
    """Derived resource cost in Munits, plus a saturated per-token density."""
    ops = float(trace.write_ops + trace.read_ops)
    compute = 2.0 * ops * float(trace.heads * trace.head_dim)
    traffic = float(trace.write_bytes + trace.read_bytes)
    cost_units = (compute + traffic) / 1e6
    per_token = cost_units / float(trace.seq_len)
    model = "Munits = (2*ops*heads*head_dim + bytes)/1e6; density = saturate(cost/seq_len)"
    return cost_units, _saturate(per_token), model


def _classify(raw: Mapping[str, float]) -> MotifClass:
    if raw["spectral_retention"] < 0.15:
        return MotifClass.DEGENERATE
    if raw["interference"] > 0.6:
        return MotifClass.INTERFERENCE_LIMITED
    if raw["protected_fraction"] >= 0.5 and raw["readout_share"] >= raw["storage_share"]:
        return MotifClass.PROTECTED_RECALL
    if raw["storage_share"] - raw["readout_share"] > 0.2:
        return MotifClass.STORAGE_DOMINANT
    if raw["readout_share"] - raw["storage_share"] > 0.2:
        return MotifClass.READOUT_DOMINANT
    return MotifClass.BALANCED


# --------------------------------------------------------------------------
# orthogonal matching pursuit
# --------------------------------------------------------------------------


def _omp(
    target: Sequence[float],
    dictionary: Mapping[str, Sequence[float]],
    max_atoms: int,
    tol: float,
) -> Tuple[List[MotifMatch], float]:
    residual = list(target)
    chosen: List[str] = []
    coeffs: List[float] = []
    budget = max(0, min(max_atoms, len(dictionary)))
    for _ in range(budget):
        if _norm(residual) <= tol:
            break
        best_name, best_score = "", 0.0
        for name, atom in dictionary.items():
            if name in chosen:
                continue
            score = abs(_dot(residual, atom))
            if score > best_score:
                best_name, best_score = name, score
        if not best_name or best_score <= _EPS:
            break
        chosen.append(best_name)
        sel = [dictionary[n] for n in chosen]
        gram = [[_dot(u, v) for v in sel] for u in sel]
        rhs = [_dot(u, target) for u in sel]
        coeffs = _solve(gram, rhs)
        residual = [
            t - math.fsum(c * a[i] for c, a in zip(coeffs, sel))
            for i, t in enumerate(target)
        ]
    matches = [
        MotifMatch(
            atom=name,
            coefficient=round(coeff, 6),
            correlation=round(_dot(target, dictionary[name]), 6),
        )
        for name, coeff in zip(chosen, coeffs)
    ]
    target_norm = _norm(target)
    residual_ratio = _norm(residual) / target_norm if target_norm > _EPS else 1.0
    return matches, _clip01(residual_ratio)


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------


def fingerprint(
    trace: Trace,
    dictionary: Mapping[str, Sequence[float]] = MOTIF_DICTIONARY,
    max_atoms: int = 3,
    tol: float = 1e-6,
) -> MotifSignature:
    """Build the typed compact signature for one verified trace."""
    problems = verify_trace(trace)
    if problems:
        raise TraceError(f"{trace.name}: " + "; ".join(problems))

    storage, readout = _storage_readout(trace)
    retention, tail = _spectrum(trace)
    protected_fraction, protected_geometry = _protected_geometry(trace)
    cost_units, cost_density, cost_model = _cost(trace)

    raw: Dict[str, float] = {
        "storage_share": round(storage, 6),
        "readout_share": round(readout, 6),
        "spectral_retention": round(retention, 6),
        "spectral_tail": round(tail, 6),
        "interference": round(_interference(trace), 6),
        "protected_fraction": round(protected_fraction, 6),
        "protected_geometry": round(protected_geometry, 6),
        "cost_density": round(cost_density, 6),
    }

    # normalization: bounded features -> unit-norm vector for matching
    vector = _unit(tuple(raw[f] for f in FEATURES))
    if max_atoms < 0 or not math.isfinite(tol) or tol < 0:
        raise ValueError("invalid matching budget or tolerance")
    normalized = {}
    for name, atom in dictionary.items():
        if not name or len(atom) != len(FEATURES) or not all(math.isfinite(v) for v in atom):
            raise ValueError("dictionary atoms must be named, finite feature vectors")
        length = math.hypot(*atom)
        if length <= _EPS or not math.isfinite(length):
            raise ValueError("dictionary atom norm must be finite and positive")
        normalized[name] = tuple(v / length for v in atom)
    matches, residual = _omp(vector, normalized, max_atoms, tol)

    scale = 1.0 / math.sqrt(float(trace.samples))
    sigma = {f: round(_BASE_SE.get(f, 0.08) * scale, 6) for f in FEATURES}
    mean_sigma = math.fsum(sigma.values()) / len(sigma)
    stderr = math.sqrt(mean_sigma * mean_sigma + (residual * residual) / trace.samples)
    confidence = _clip01((1.0 - residual) * (1.0 - mean_sigma))
    interval = (
        round(_clip01(confidence - 2.0 * stderr), 6),
        round(_clip01(confidence + 2.0 * stderr), 6),
    )
    uncertainty = Uncertainty(
        samples=trace.samples,
        feature_sigma=sigma,
        residual=round(residual, 6),
        confidence=round(confidence, 6),
        interval=interval,
    )

    motif = _classify(raw)
    pct = lambda x: int(round(100.0 * _clip01(x)))
    atoms = "+".join(m.atom for m in matches) or "none"
    token = (
        f"{SCHEMA}/{motif.value}"
        f"/s{pct(raw['storage_share']):02d}r{pct(raw['readout_share']):02d}"
        f"k{pct(raw['spectral_retention']):02d}t{pct(raw['spectral_tail']):02d}"
        f"x{pct(raw['interference']):02d}p{pct(raw['protected_fraction']):02d}"
        f"g{pct(raw['protected_geometry']):02d}"
        f"/c{cost_units:.3g}/{atoms}"
        f"/u{uncertainty.confidence:.2f}[{interval[0]:.2f},{interval[1]:.2f}]"
    )

    return MotifSignature(
        schema=SCHEMA,
        trace=trace.name,
        motif=motif,
        raw=raw,
        vector=tuple(round(v, 6) for v in vector),
        cost_units=round(cost_units, 6),
        cost_model=cost_model,
        matches=tuple(matches),
        uncertainty=uncertainty,
        token=token,
    )


def fingerprint_many(
    traces: Iterable[Trace],
    dictionary: Mapping[str, Sequence[float]] = MOTIF_DICTIONARY,
    max_atoms: int = 3,
    skip_invalid: bool = True,
) -> Tuple[List[MotifSignature], List[str]]:
    """Fingerprint every verified trace; return (signatures, skipped reasons)."""
    signatures: List[MotifSignature] = []
    skipped: List[str] = []
    for trace in traces:
        try:
            signatures.append(fingerprint(trace, dictionary, max_atoms))
        except TraceError as exc:
            if not skip_invalid:
                raise
            skipped.append(str(exc))
    return signatures, skipped
