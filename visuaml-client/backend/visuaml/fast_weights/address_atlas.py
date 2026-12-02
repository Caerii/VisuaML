"""VisuaML fast-weight address atlas.

A *projected-address atlas* describes how a bank of attention-style heads carves
the model space ``R^d`` into addressable directions.  Each head ``h`` owns a real
matrix ``A_h`` of shape ``(k_h, d)``; the *address space* of the head is the row
space of ``A_h`` and its *spectrum* is the singular values of ``A_h``.

The atlas validates six coupled properties and emits one certificate per check:

``rank_cap``        numeric rank of ``A_h`` must not exceed its cap;
``shared_scale``    all heads must agree on one top singular value (the shared
                    scale), either a caller-supplied target or the mean of the
                    observed tops;
``protected_leak``  the address space must stay clear of a protected subspace
                    (cosine of the smallest principal angle, 0 = orthogonal);
``min_relative_singular_value``        the smallest retained singular value, expressed relative to
                    the shared scale, must stay above a floor (no collapsed
                    addresses);
``overlap``         distinct heads must stay close to orthogonal (largest cosine
                    of the principal angles between their address spaces);
``residual``        probe vectors must be reconstructible from the union of all
                    address spaces (largest relative residual norm).

Every certificate carries a witness: the unit vector, head pair or probe index
that attains the reported value, so failures are reproducible by construction.
Nothing here mutates its inputs and no check raises on violation -- callers read
:attr:`AtlasReport.failed`.

Run ``python address_atlas.py`` for the worked NumPy example in :func:`example`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from operator import index
from typing import Final, Literal, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "Array",
    "AtlasError",
    "AtlasReport",
    "AtlasSpec",
    "Certificate",
    "CertificateKind",
    "HeadAtlas",
    "HeadSpec",
    "Witness",
    "build_atlas",
    "example",
]

Array = NDArray[np.float64]

CertificateKind = Literal[
    "rank_cap",
    "shared_scale",
    "protected_leak",
    "min_relative_singular_value",
    "overlap",
    "residual",
]

Sense = Literal["<=", ">="]

#: Slack allowed when comparing a measured value against its bound.
TOL: Final[float] = 1e-9


class AtlasError(ValueError):
    """Raised for malformed inputs (bad shapes, non-finite data, bad bounds)."""


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HeadSpec:
    """One head: a ``(k, d)`` address matrix plus an optional rank cap override."""

    name: str
    matrix: Array = field(repr=False)
    rank_cap: int | None = None


@dataclass(frozen=True)
class AtlasSpec:
    """Bounds for the atlas.  ``min_relative_singular_value`` is relative to the shared scale."""

    rank_cap: int = 2
    scale: float | None = None
    scale_tol: float = 0.05
    min_relative_singular_value: float = 0.25
    max_overlap: float = 0.35
    max_protected_leak: float = 0.05
    max_residual: float = 0.05
    rtol: float = 1e-10

    def validate(self) -> None:
        if index(self.rank_cap) < 0:
            raise AtlasError("rank_cap must be non-negative")
        if self.scale is not None and (not np.isfinite(self.scale) or self.scale <= 0.0):
            raise AtlasError("scale must be positive when given")
        for name in ("scale_tol", "min_relative_singular_value", "max_overlap", "max_protected_leak",
                     "max_residual", "rtol"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise AtlasError(f"{name} must be finite and non-negative")


# --------------------------------------------------------------------------- #
# outputs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Witness:
    """What attains a certificate's value."""

    heads: tuple[int, ...] = ()
    probe: int | None = None
    vectors: tuple[Array, ...] = field(default=(), repr=False)

    def describe(self) -> str:
        parts: list[str] = []
        if self.heads:
            parts.append("heads=" + ",".join(str(h) for h in self.heads))
        if self.probe is not None:
            parts.append(f"probe={self.probe}")
        if self.vectors:
            parts.append(f"vectors={len(self.vectors)}")
        return " ".join(parts) or "none"


@dataclass(frozen=True)
class Certificate:
    """A single checked bound: ``value <sense> bound``."""

    kind: CertificateKind
    subject: str
    value: float
    bound: float
    sense: Sense
    passed: bool
    slack: float
    witness: Witness
    detail: str = ""

    def __str__(self) -> str:  # pragma: no cover - formatting only
        flag = "ok  " if self.passed else "FAIL"
        return (
            f"[{flag}] {self.kind:<14} {self.subject:<18} "
            f"{self.value:.6g} {self.sense} {self.bound:.6g} "
            f"(slack {self.slack:+.3g}; witness {self.witness.describe()})"
            + (f" -- {self.detail}" if self.detail else "")
        )


@dataclass(frozen=True)
class HeadAtlas:
    """Per-head geometry extracted once and reused by every check."""

    index: int
    name: str
    shape: tuple[int, int]
    rank: int
    singular_values: Array = field(repr=False)
    basis: Array = field(repr=False)  # (d, rank) orthonormal address basis

    @property
    def top(self) -> float:
        return float(self.singular_values[0]) if self.rank else 0.0

    @property
    def bottom(self) -> float:
        return float(self.singular_values[self.rank - 1]) if self.rank else 0.0


@dataclass(frozen=True)
class AtlasReport:
    """Full atlas: per-head geometry, the shared scale, and all certificates."""

    spec: AtlasSpec
    dim: int
    scale: float
    scale_source: Literal["given", "inferred"]
    heads: tuple[HeadAtlas, ...]
    certificates: tuple[Certificate, ...]

    @property
    def failed(self) -> tuple[Certificate, ...]:
        """Only the violated certificates, in check order."""
        return tuple(c for c in self.certificates if not c.passed)

    @property
    def ok(self) -> bool:
        return not self.failed

    def by_kind(self, kind: CertificateKind) -> tuple[Certificate, ...]:
        return tuple(c for c in self.certificates if c.kind == kind)

    def summary(self) -> str:
        lines = [
            f"atlas d={self.dim} heads={len(self.heads)} "
            f"scale={self.scale:.6g} ({self.scale_source}) "
            f"{'OK' if self.ok else f'{len(self.failed)} FAILED'}"
        ]
        lines += [
            f"  head {h.index} {h.name!r}: shape={h.shape} rank={h.rank} "
            f"top={h.top:.4g} bottom={h.bottom:.4g}"
            for h in self.heads
        ]
        lines += [f"  {c}" for c in self.certificates]
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _as_matrix(label: str, data: object, dim: int | None = None) -> Array:
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise AtlasError(f"{label} must be 2-D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise AtlasError(f"{label} contains non-finite entries")
    if dim is not None and arr.shape[1] != dim:
        raise AtlasError(f"{label} has {arr.shape[1]} columns, expected {dim}")
    return arr


def _canonical_signs(basis: Array) -> Array:
    """Fix the sign of each column so reruns give identical witnesses."""
    if basis.size == 0:
        return basis
    pivots = np.argmax(np.abs(basis), axis=0)
    signs = np.sign(basis[pivots, np.arange(basis.shape[1])])
    signs[signs == 0.0] = 1.0
    return basis * signs


def _row_space(matrix: Array, rtol: float) -> tuple[Array, Array]:
    """Return ``(singular_values, orthonormal row-space basis of shape (d, r))``."""
    d = matrix.shape[1]
    if matrix.size == 0:
        return np.zeros(0), np.zeros((d, 0))
    sv, vt = np.linalg.svd(matrix, full_matrices=False)[1:]
    cutoff = rtol * float(sv[0]) if sv.size and sv[0] > 0.0 else 0.0
    rank = int(np.count_nonzero(sv > cutoff))
    return sv, _canonical_signs(np.ascontiguousarray(vt[:rank].T))


def _principal(left: Array, right: Array) -> tuple[float, Array, Array]:
    """Largest cosine between two orthonormal bases, plus the attaining vectors."""
    if left.shape[1] == 0 or right.shape[1] == 0:
        zero = np.zeros(left.shape[0])
        return 0.0, zero, zero
    u, s, vt = np.linalg.svd(left.T @ right, full_matrices=False)
    cos = float(np.clip(s[0], 0.0, 1.0))
    return cos, left @ u[:, 0], right @ vt[0]


def _cert(
    kind: CertificateKind,
    subject: str,
    value: float,
    bound: float,
    sense: Sense,
    witness: Witness,
    detail: str = "",
) -> Certificate:
    value, bound = float(value), float(bound)
    slack = bound - value if sense == "<=" else value - bound
    return Certificate(
        kind=kind,
        subject=subject,
        value=value,
        bound=bound,
        sense=sense,
        passed=bool(slack >= -TOL),
        slack=slack,
        witness=witness,
        detail=detail,
    )


def _normalize_heads(
    heads: Sequence[HeadSpec] | Mapping[str, Array],
) -> tuple[HeadSpec, ...]:
    if isinstance(heads, Mapping):
        return tuple(HeadSpec(name=k, matrix=np.asarray(v, dtype=np.float64))
                     for k, v in heads.items())
    out: list[HeadSpec] = []
    for i, spec in enumerate(heads):
        if not isinstance(spec, HeadSpec):
            raise AtlasError(f"head {i} must be a HeadSpec, got {type(spec).__name__}")
        out.append(spec)
    return tuple(out)


# --------------------------------------------------------------------------- #
# atlas
# --------------------------------------------------------------------------- #
def build_atlas(
    heads: Sequence[HeadSpec] | Mapping[str, Array],
    spec: AtlasSpec | None = None,
    *,
    protected: Array | None = None,
    probes: Array | None = None,
) -> AtlasReport:
    """Build the atlas and return every certificate, passed and failed.

    ``protected`` is a ``(d, p)`` matrix whose column span must be avoided; it is
    orthonormalized internally.  ``probes`` is an ``(n, d)`` matrix of vectors the
    atlas is expected to address.  Violations never raise -- inspect
    :attr:`AtlasReport.failed`.
    """
    spec = spec or AtlasSpec()
    spec.validate()
    specs = _normalize_heads(heads)
    if not specs:
        raise AtlasError("at least one head is required")

    dim = _as_matrix(f"head {specs[0].name!r}", specs[0].matrix).shape[1]
    atlas: list[HeadAtlas] = []
    for i, head in enumerate(specs):
        matrix = _as_matrix(f"head {head.name!r}", head.matrix, dim)
        sv, basis = _row_space(matrix, spec.rtol)
        atlas.append(
            HeadAtlas(
                index=i,
                name=head.name,
                shape=(matrix.shape[0], matrix.shape[1]),
                rank=basis.shape[1],
                singular_values=sv,
                basis=basis,
            )
        )

    tops = np.array([h.top for h in atlas], dtype=np.float64)
    if spec.scale is not None:
        scale, scale_source = float(spec.scale), "given"
    else:
        mean = float(tops.mean())
        scale, scale_source = (mean if mean > 0.0 else 1.0), "inferred"

    certs: list[Certificate] = []

    # 1. rank caps (per head, optional per-head override)
    for head, head_spec in zip(atlas, specs):
        cap = spec.rank_cap if head_spec.rank_cap is None else head_spec.rank_cap
        if index(cap) < 0:
            raise AtlasError(f"rank_cap for head {head.name!r} must be non-negative")
        certs.append(
            _cert("rank_cap", f"{head.index}:{head.name}", head.rank, cap, "<=",
                  Witness(heads=(head.index,)),
                  detail=f"numeric rank at rtol={spec.rtol:g}")
        )

    # 2. shared scale: worst relative deviation from the common scale
    deviations = np.abs(tops - scale) / scale
    worst = int(np.argmax(deviations))
    certs.append(
        _cert("shared_scale", "atlas", float(deviations[worst]), spec.scale_tol, "<=",
              Witness(heads=(worst,)),
              detail=f"top singular values {np.array2string(tops, precision=4)}")
    )

    # 3. protected leak (per head)
    if protected is not None:
        prot = _as_matrix("protected", protected)
        if prot.shape[0] != dim:
            raise AtlasError(f"protected has {prot.shape[0]} rows, expected {dim}")
        prot_basis = _row_space(prot.T, spec.rtol)[1]
        for head in atlas:
            cos, head_vec, prot_vec = _principal(head.basis, prot_basis)
            certs.append(
                _cert("protected_leak", f"{head.index}:{head.name}", cos,
                      spec.max_protected_leak, "<=",
                      Witness(heads=(head.index,),
                              vectors=(_canonical_signs(head_vec[:, None])[:, 0],
                                       _canonical_signs(prot_vec[:, None])[:, 0])),
                      detail="cos of smallest principal angle to protected span")
            )

    # 4. minimum norm, relative to the shared scale (per head)
    for head in atlas:
        rel = head.bottom / scale
        vec = head.basis[:, head.rank - 1] if head.rank else np.zeros(dim)
        certs.append(
            _cert("min_relative_singular_value", f"{head.index}:{head.name}", rel, spec.min_relative_singular_value, ">=",
                  Witness(heads=(head.index,), vectors=(vec,)),
                  detail="smallest retained singular value / shared scale")
        )

    # 5. pairwise overlap
    for i, left in enumerate(atlas):
        for right in atlas[i + 1:]:
            cos, lv, rv = _principal(left.basis, right.basis)
            certs.append(
                _cert("overlap", f"{left.index}:{left.name}|{right.index}:{right.name}",
                      cos, spec.max_overlap, "<=",
                      Witness(heads=(left.index, right.index),
                              vectors=(_canonical_signs(lv[:, None])[:, 0],
                                       _canonical_signs(rv[:, None])[:, 0])),
                      detail="largest cos of principal angles between address spaces")
            )

    # 6. witnessed residual of the probes against the union of address spaces
    if probes is not None:
        probe_matrix = _as_matrix("probes", probes, dim)
        bases = [h.basis for h in atlas if h.rank]
        stacked = np.hstack(bases) if bases else np.zeros((dim, 0))
        union = _row_space(stacked.T, spec.rtol)[1]
        norms = np.linalg.norm(probe_matrix, axis=1)
        if union.shape[1]:
            residual_vectors = probe_matrix - (probe_matrix @ union) @ union.T
        else:
            residual_vectors = probe_matrix.copy()
        residuals = np.linalg.norm(residual_vectors, axis=1)
        relative = np.divide(residuals, norms, out=np.zeros_like(residuals),
                             where=norms > 0.0)
        idx = int(np.argmax(relative)) if relative.size else 0
        vectors = ((probe_matrix[idx], residual_vectors[idx])
                   if relative.size else ())
        certs.append(
            _cert("residual", "probes", float(relative[idx]) if relative.size else 0.0,
                  spec.max_residual, "<=",
                  Witness(probe=idx if relative.size else None, vectors=vectors),
                  detail=f"relative residual of {probe_matrix.shape[0]} probe(s) "
                         f"against a rank-{union.shape[1]} union")
        )

    return AtlasReport(
        spec=spec,
        dim=dim,
        scale=scale,
        scale_source=scale_source,  # type: ignore[arg-type]
        heads=tuple(atlas),
        certificates=tuple(certs),
    )


# --------------------------------------------------------------------------- #
# reproducible example
# --------------------------------------------------------------------------- #
def example() -> AtlasReport:
    """Three rank-2 heads on ``R^8``; the last one leaks into protected space.

    Seeded, so the two failing certificates (``protected_leak`` on head 2 and the
    probe ``residual``) and their witnesses are identical on every run.
    """
    rng = np.random.default_rng(20261202)
    dim = 8
    frame = _canonical_signs(np.linalg.qr(rng.standard_normal((dim, dim)))[0])
    protected, free = frame[:, :2], frame[:, 2:]  # 2 protected + 6 free directions

    sigma = np.array([1.0, 0.6])  # shared top scale 1.0, relative floor 0.6
    leak = 0.3
    tainted = leak * protected[:, 0] + np.sqrt(1.0 - leak**2) * free[:, 5]

    heads = (
        HeadSpec("read", sigma[:, None] * free[:, 0:2].T),
        HeadSpec("write", sigma[:, None] * free[:, 2:4].T),
        HeadSpec("gate", sigma[:, None] * np.stack([free[:, 4], tainted])),
    )
    probes = free.T  # the six free directions the atlas should address

    return build_atlas(heads, AtlasSpec(rank_cap=2, scale=1.0),
                       protected=protected, probes=probes)


if __name__ == "__main__":  # pragma: no cover - manual run
    report = example()
    print(report.summary())
    print(f"\nfailed certificates: {len(report.failed)}")
    for certificate in report.failed:
        print(f"  {certificate.kind}: {certificate.subject} -> "
              f"{certificate.value:.4f} {certificate.sense} {certificate.bound:.4f}")
