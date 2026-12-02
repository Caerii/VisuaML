"""Check exact affine tie semantics and numerical certificates for bounded edits."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint, linprog, minimize, nnls

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
OUT = EVIDENCE / "local-predictive-reachability.json"
SEED = 704923


def bounds(z, v, t):
    lo, hi = Fraction(0), None
    include_lo, include_hi = True, True
    for j in range(len(z)):
        if j == t:
            continue
        initial = z[t] - z[j]
        rate = v[t] - v[j]
        allow_equal = t < j
        if not rate:
            if initial < 0 or initial == 0 and not allow_equal:
                return None
            continue
        cross = Fraction(-initial, rate)
        if rate > 0:
            if cross > lo:
                lo, include_lo = cross, allow_equal
            elif cross == lo:
                include_lo &= allow_equal
        elif hi is None or cross < hi:
            hi, include_hi = cross, allow_equal
        elif cross == hi:
            include_hi &= allow_equal
    if hi is not None and (lo > hi or lo == hi and not (include_lo and include_hi)):
        return None
    return lo, hi, include_lo, include_hi


def in_interval(alpha, region):
    if region is None:
        return False
    lo, hi, closed_lo, closed_hi = region
    return (alpha > lo or closed_lo and alpha == lo) and (
        hi is None or alpha < hi or closed_hi and alpha == hi
    )


def exact_cases(rng, n=120):
    verified = []
    for _ in range(n):
        z = rng.integers(-9, 10, size=12).tolist()
        v = rng.integers(-4, 5, size=12).tolist()
        target = int(rng.integers(len(z)))
        region = bounds(z, v, target)
        points = {Fraction(i, 4) for i in range(64)}
        points.update(
            Fraction(z[j] - z[target], v[target] - v[j])
            for j in range(len(z))
            if v[j] != v[target] and Fraction(z[j] - z[target], v[target] - v[j]) >= 0
        )
        for a in points:
            score = [u + a * w for u, w in zip(z, v, strict=True)]
            winner = max(range(len(score)), key=lambda i: (score[i], -i))
            assert (winner == target) == in_interval(a, region)
        verified.append(
            {
                "z": z,
                "direction": v,
                "target": target,
                "test_points": len(points),
                "region": None
                if region is None
                else [None if x is None else str(x) for x in region],
            }
        )
    return verified


def solve(a, b):
    # Unit box is encoded as additional inequalities, making its dual checkable.
    feasible = linprog(
        np.zeros(a.shape[1]), A_ub=-a, b_ub=-b, bounds=(None, None), method="highs"
    )
    if feasible.status == 2:
        dual = linprog(
            -b,
            A_eq=np.vstack((a.T, np.ones(len(a)))),
            b_eq=[0] * a.shape[1] + [1],
            bounds=(0, None),
            method="highs",
        )
        assert dual.success and abs(dual.x.sum() - 1) < 1e-8
        assert np.max(abs(a.T @ dual.x)) < 1e-8 and float(b @ dual.x) > 1e-8
        return {
            "infeasible": True,
            "farkas": dual.x.tolist(),
            "positive_separation": float(b @ dual.x),
        }
    assert feasible.success
    optimum = minimize(
        lambda x: 0.5 * (x @ x),
        feasible.x,
        jac=lambda x: x,
        constraints=[LinearConstraint(a, b, np.inf)],
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 300},
    )
    assert optimum.success and (a @ optimum.x - b).min() > -1e-8
    active = np.where(a @ optimum.x - b < 1e-7)[0]
    lam, res = (
        nnls(a[active].T, optimum.x)
        if len(active)
        else (np.zeros(0), float(np.linalg.norm(optimum.x)))
    )
    assert res < 1e-6
    return {
        "infeasible": False,
        "solution": optimum.x.tolist(),
        "norm": float(np.linalg.norm(optimum.x)),
        "active": active.tolist(),
        "dual": lam.tolist(),
        "stationarity_residual": float(res),
    }


def vector_cases(rng):
    rows = []
    for i in range(32):
        base = rng.normal(size=(25, 4))
        planted = rng.uniform(-0.7, 0.7, size=4)
        target = base @ planted - rng.uniform(0.02, 0.8, size=25)
        a = np.vstack((base, np.eye(4), -np.eye(4)))
        b = np.r_[target, -np.ones(8)]
        if i % 4 == 0:
            a = np.vstack((a, np.eye(4)[0], -np.eye(4)[0]))
            b = np.r_[b, 0.4, 0.4]
        answer = solve(a, b)
        assert answer["infeasible"] == (i % 4 == 0)
        rows.append({"a": a.tolist(), "b": b.tolist(), "result": answer})
    return rows


def archive():
    raw = json.loads((EVIDENCE / "local-functional-geometry.json").read_bytes())
    source = json.loads(
        (EVIDENCE / "local-computational-addressing-crossed.json").read_bytes()
    )
    counts = {}
    for alias, r in raw["models"].items():
        summary = Counter()
        for bank, src in zip(
            r["responses"]["archived"], source["models"][alias]["banks"], strict=True
        ):
            offset = 0
            for b in bank["batches"]:
                for j, interval in enumerate(b["arms"]["learned"]["intervals"]):
                    row = bank["rows"][offset + j]
                    role = src["policies"][row["policy"]].rsplit(" ", 1)[-1]
                    intended = (
                        ("Review", "Dispatch", "Records").index(role) + row["category"]
                    ) % 3
                    summary["wrong_binding"] += int(b["chosen_code"][j] != intended)
                    if not interval["possible"]:
                        summary["direction_incompatible"] += 1
                    elif interval["minimum"] > 1:
                        summary["insufficient_gain"] += 1
                    elif interval["maximum"] is not None and interval["maximum"] < 1:
                        summary["excessive_gain"] += 1
                    else:
                        summary["near_boundary"] += 1
                offset += len(b["targets"])
            assert offset == len(bank["rows"])
        counts[alias] = dict(summary)
    return counts


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--reload", action="store_true")
    a = p.parse_args()
    rng = np.random.default_rng(SEED)
    table = {
        "format": "visuaml-predictive-reachability-v1",
        "seed": SEED,
        "archived": archive(),
        "ties": exact_cases(rng),
        "minimum_norm": vector_cases(rng),
    }
    raw = json.dumps(table, separators=(",", ":"), allow_nan=False) + "\n"
    if a.write:
        OUT.write_text(raw, encoding="utf-8", newline="\n")
    if a.reload:
        assert OUT.read_bytes() == raw.encode()
    print(
        table["archived"],
        "exact gain checks",
        sum(r["test_points"] for r in table["ties"]),
        "min-norm fixtures",
        len(table["minimum_norm"]),
    )


if __name__ == "__main__":
    main()
