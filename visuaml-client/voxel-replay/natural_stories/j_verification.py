"""Compare interval and normalization-specific proofs for frozen head exports."""

from argparse import ArgumentParser
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter

from .common import digest, read, save
from .nonlinear_certificate import (
    affine,
    bounds,
    denominator_envelope,
    dot,
    norm_bounds,
    root,
    split,
    verify_export,
)


def quadratic_bernstein(matrix, box):
    """Bound q on a rectangle via its nine tensor-product Bernstein coefficients."""
    lo = [Q(1), *(a for a, _ in box)]
    width = [b - a for a, b in box]
    at_lo = [dot(row, lo) for row in matrix]
    offset = dot(lo, at_lo)
    coefficients = [
        offset
        + i * width[0] * at_lo[1]
        + j * width[1] * at_lo[2]
        + (i == 2) * width[0] ** 2 * matrix[1][1]
        + (j == 2) * width[1] ** 2 * matrix[2][2]
        + Q(i * j, 2) * width[0] * width[1] * matrix[1][2]
        for i in range(3)
        for j in range(3)
    ]
    return min(coefficients), max(coefficients)


def rejects(row, gram, box, center, method):
    a, d = row[:-1], row[-1]
    lower, upper = affine(a, box)
    if method == "cone" and d < 0:
        # PSD Gram gives <center, x>_G / ||center||_G <= ||x||_G.
        # Bound the affine inner product and positive normalization independently.
        covector = [dot(r, center) for r in gram]
        rlo, rhi = root(dot(covector, center))
        if rlo:
            cmin = affine(covector, box)[0]
            # Bound (L * ||center|| + d * <center,x>) before dividing.
            # Pick endpoint using the sign of L to include both cases.
            return upper * (rhi if upper >= 0 else rlo) + d * cmin < 0
    if method == "polynomial" and (d < 0 or lower < 0):
        if d <= 0 and upper < 0:
            return True
        matrix = [
            [x * y - d**2 * g for y, g in zip(a, line, strict=True)]
            for x, line in zip(a, gram, strict=True)
        ]
        pmin, pmax = quadratic_bernstein(matrix, box)
        return pmax < 0 if d < 0 else upper < 0 and pmin > 0
    return False


def run_case(row, method, cap):
    gram = [list(map(Q, r)) for r in row["gram"]]
    constraints = [list(map(Q, r)) for r in row["constraints"]]
    a, b, c = gram[1][1], gram[1][2], gram[2][2]
    p, q = gram[0][1:]
    det = a * c - b * b
    if not (
        all(gram[i][j] == gram[j][i] for i in range(3) for j in range(3))
        and a > 0
        and det > 0
        and gram[0][0] * det > c * p * p - 2 * b * p * q + a * q * q
    ):
        raise ValueError("certificate requires a positive definite Gram matrix")
    region = [(-Q(row["budget"]), Q(row["budget"]))] * 2
    start = perf_counter()
    stack = [((), region)]
    leaves = []
    visited = 0
    while stack and perf_counter() - start < cap:
        path, box = stack.pop()
        visited += 1
        envelope = (
            denominator_envelope(gram, box)
            if method == "hessian"
            else (*norm_bounds(gram, box), None)
        )
        center = [Q(1), *((lo + hi) / 2 for lo, hi in box)]
        for rival, constraint in enumerate(constraints):
            proof = "interval"
            if bounds(constraint, box, envelope)[1] >= 0:
                proof = next(
                    (
                        hint
                        for hint in ("polynomial", "cone")
                        if method in (hint, "hybrid")
                        and rejects(constraint, gram, box, center, hint)
                    ),
                    None,
                )
            if proof is not None:
                leaves.append((path, rival, proof))
                break
        else:
            if len(path) == 5:
                return {
                    "certified": False,
                    "visited": visited,
                    "seconds": perf_counter() - start,
                }
            axis = max(range(2), key=lambda i: box[i][1] - box[i][0])
            stack.extend(
                ((*path, (axis, side)), piece)
                for side, piece in enumerate(split(box, axis))
            )
    if stack:
        return {
            "certified": False,
            "visited": visited,
            "seconds": perf_counter() - start,
            "expired": True,
        }
    by_path = {path: (rival, kind) for path, rival, kind in leaves}
    verified = set()

    def check(path, box):
        if path not in by_path:
            axes = {
                leaf[len(path)][0]
                for leaf in by_path
                if len(leaf) > len(path) and leaf[: len(path)] == path
            }
            if len(axes) != 1:
                raise ValueError("incomplete cover")
            axis = axes.pop()
            for side, piece in enumerate(split(box, axis)):
                check((*path, (axis, side)), piece)
            return
        rival, kind = by_path[path]
        if kind == "interval":
            envelope = (
                denominator_envelope(gram, box)
                if method == "hessian"
                else (*norm_bounds(gram, box), None)
            )
            valid = bounds(constraints[rival], box, envelope)[1] < 0
        else:
            center = [Q(1), *((lo + hi) / 2 for lo, hi in box)]
            valid = rejects(constraints[rival], gram, box, center, kind)
        if not valid:
            raise ValueError("invalid rival proof")
        verified.add(path)

    check((), region)
    elapsed = perf_counter() - start
    return {
        "certified": len(verified) == len(leaves) and elapsed <= cap,
        "visited": visited,
        "seconds": elapsed,
        "expired": elapsed > cap,
        "leaves": leaves,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prior = read(args.source)
    methods = ("interval", "hessian", "cone", "polynomial", "hybrid")
    panel = []
    for i, row in enumerate(prior["cases"]):
        result = {method: run_case(row, method, 1.0) for method in methods}
        if row["disposition"] == "native_witness" and any(
            x["certified"] for x in result.values()
        ):
            raise ValueError("verify exported versus archived native witness")
        panel.append(
            {
                "case": i,
                "model": row["model"],
                "budget": row["budget"],
                "native_margin_archived": row["native_witness_margin"],
                "methods": result,
            }
        )
    # A near-parallel margin with exact sign-separated cancellation.
    # The problem is rank two and the unused axis keeps the Gram positive definite.
    stress = {
        "gram": [[1e-6, 0, 0], [0, 1, 0], [0, 0, 1e-8]],
        "constraints": [[0, 1, 0, -1]],
        "budget": 1,
    }
    analytic = {method: run_case(stress, method, 1.0) for method in methods}
    if not analytic["polynomial"]["certified"]:
        raise ValueError("polynomial cancellation certificate failed")
    save(
        args.output,
        {
            "input_sha256": digest(args.source),
            "verified_archived_certificates": verify_export(args.source),
            "wall_cap": 1.0,
            "analytic_cancellation_fixture": analytic,
            "panel": panel,
        },
    )
