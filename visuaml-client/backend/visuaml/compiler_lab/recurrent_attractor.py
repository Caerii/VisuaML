"""Certify a fixed-gate recurrent attractor on a full-dimensional box."""

from dataclasses import dataclass
from fractions import Fraction

from .recurrent_line import RecurrentReLU


class AttractorRejected(ValueError):
    """The proposed activation pattern does not certify a contracting box."""


def _dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), Fraction(0))


def _solve(matrix, values):
    """Solve a small exact rational linear system."""
    rows = [list(row) + [value] for row, value in zip(matrix, values, strict=True)]
    n = len(rows)
    for col in range(n):
        pivot = next((r for r in range(col, n) if rows[r][col]), None)
        if pivot is None:
            raise AttractorRejected("The proposed linear system is singular.")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        rows[col] = [x / rows[col][col] for x in rows[col]]
        for r in range(n):
            if r != col and rows[r][col]:
                rows[r] = [x - rows[r][col] * y for x, y in zip(rows[r], rows[col], strict=True)]
    return tuple(row[-1] for row in rows)


@dataclass(frozen=True, slots=True)
class AffineAttractor:
    center: tuple[Fraction, ...]
    radii: tuple[Fraction, ...]
    matrix: tuple[tuple[Fraction, ...], ...]
    gain: Fraction
    block_steps: int


def certify_affine_attractor(cell: RecurrentReLU, sample, controls, *, radius_cap=1):
    """Use one proposed gate pattern, then verify every phase over the entire box.

    The returned box is invariant at block boundaries. Inside it, the exact
    block is center + matrix @ (state - center). Samples only propose a
    pattern. The proof uses rational affine coefficients and inequalities.
    """
    sample, controls = tuple(map(Fraction, sample)), tuple(map(Fraction, controls))
    cap = Fraction(radius_cap)
    n = len(cell.skip)
    if len(sample) != n or not controls or cap <= 0:
        raise ValueError("Expected a matching state, nonempty controls, and positive radius cap.")
    zero, one = Fraction(0), Fraction(1)
    identity = tuple(tuple(Fraction(i == j) for j in range(n)) for i in range(n))
    state = tuple((*row, zero) for row in identity)
    signed_gates = []
    probe = (*sample, one)
    zeros = (zero,) * n
    for control in controls:
        inputs = (*state, (*zeros, control), (*zeros, one))
        columns = tuple(zip(*inputs, strict=True))
        gates = tuple(tuple(_dot(row, column) for column in columns) for row in cell.gates)
        live = tuple(_dot(row, probe) > 0 for row in gates)
        signed_gates.extend(row if active else tuple(-x for x in row)
                            for row, active in zip(gates, live, strict=True))
        active_columns = tuple(tuple(row[k] if active else zero
                                     for row, active in zip(gates, live, strict=True)) for k in range(n + 1))
        state = tuple(tuple(_dot(skip, col) + _dot(mix, gate_col)
                            for col, gate_col in zip(columns, active_columns, strict=True))
                      for skip, mix in zip(cell.skip, cell.mix, strict=True))

    matrix = tuple(row[:-1] for row in state)
    offset = tuple(row[-1] for row in state)
    center = _solve(tuple(tuple(a - b for a, b in zip(i, m, strict=True))
                          for i, m in zip(identity, matrix, strict=True)), offset)
    absolute = tuple(tuple(abs(x) for x in row) for row in matrix)
    widths = _solve(tuple(tuple(a - b for a, b in zip(i, m, strict=True))
                          for i, m in zip(identity, absolute, strict=True)), (one,) * n)
    if any(width <= 0 for width in widths):
        raise AttractorRejected("No positive contracting box for the proposed return matrix.")
    widths = tuple(w / max(widths) for w in widths)
    gain = max(_dot(row, widths) / width for row, width in zip(absolute, widths, strict=True))
    if gain >= 1:
        raise AttractorRejected("The weighted box gain is not strictly contracting.")

    radius = cap
    for row in signed_gates:
        margin = _dot(row, (*center, one))
        sensitivity = _dot(tuple(abs(x) for x in row[:-1]), widths)
        if margin < 0 or (margin == 0 and sensitivity > 0):
            raise AttractorRejected("The fixed point does not admit a positive box for these gates.")
        if sensitivity:
            radius = min(radius, margin / sensitivity)
    return AffineAttractor(center, tuple(radius * w for w in widths), matrix, gain, len(controls))
