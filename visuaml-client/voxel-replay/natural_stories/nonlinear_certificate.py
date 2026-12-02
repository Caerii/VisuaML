"""Bound the complete readout after GPT-2 LayerNorm or Qwen RMSNorm."""

from argparse import ArgumentParser
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import differential_evolution
import torch
from transformers import AutoTokenizer

from .backend import Backend
from .common import CHECKPOINTS, digest, save, snapshot


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def affine(a, box):
    pairs = [sorted((v * lo, v * hi)) for v, (lo, hi) in zip(a[1:], box, strict=True)]
    return a[0] + sum(v[0] for v in pairs), a[0] + sum(v[1] for v in pairs)


def root(v):
    scale = 10**10
    lo = isqrt((v.numerator * scale**2) // v.denominator)
    return Q(lo, scale), Q(lo + 1, scale)


def norm_bounds(g, box):
    # Exact quadratic interval for squared norm. This also yields a bound
    # on the nonlinear change from a tangent denominator approximation.
    low = high = g[0][0]
    for i, (lo, hi) in enumerate(box, 1):
        lo2, hi2 = sorted((lo * lo, hi * hi))
        low += g[i][i] * (0 if lo <= 0 <= hi else lo2)
        high += g[i][i] * hi2
        p, q = sorted((2 * g[0][i] * lo, 2 * g[0][i] * hi))
        low += p
        high += q
        for j, (prev_lo, prev_hi) in enumerate(box[: i - 1], 1):
            x = [2 * g[i][j] * a * b for a in (lo, hi) for b in (prev_lo, prev_hi)]
            low += min(x)
            high += max(x)
    lower, _ = root(max(low, Q(0)))
    _, upper = root(high)
    return lower, upper


def denominator_envelope(g, box):
    lower, upper = norm_bounds(g, box)
    if not lower:
        return lower, upper, None
    middle = [Q(1)] + [(lo + hi) / 2 for lo, hi in box]
    radius = [(hi - lo) / 2 for lo, hi in box]
    at_center = [dot(row, middle) for row in g]
    center_lower, center_upper = root(dot(middle, at_center))
    if not center_lower:
        return lower, upper, None
    derivative = [sorted((v / center_lower, v / center_upper)) for v in at_center[1:]]
    max_linear = [max(map(abs, affine(row, box))) for row in g[1:]]
    quadratic = sum(
        radius[i] * radius[j] * abs(g[i + 1][j + 1])
        for i in range(len(radius))
        for j in range(len(radius))
    )
    remainder = (quadratic / lower + dot(radius, max_linear) ** 2 / lower**3) / 2
    return (
        lower,
        upper,
        (middle, radius, (center_lower, center_upper), derivative, remainder),
    )


def bounds(c, box, envelope):
    lower, upper, tangent = envelope
    u, v = affine(c[:-1], box)
    lo, hi = sorted((c[-1] * lower, c[-1] * upper))
    direct = (u + lo, v + hi)
    if tangent is None:
        return direct
    middle, radius, center, derivatives, remainder = tangent
    p, q = sorted(c[-1] * x for x in center)
    shift = dot(c[:-1], middle)
    deviations = sum(
        r * max(abs(s + c[-1] * a), abs(s + c[-1] * b))
        for r, s, (a, b) in zip(radius, c[1:-1], derivatives, strict=True)
    )
    error = deviations + abs(c[-1]) * remainder
    return max(direct[0], shift + p - error), min(direct[1], shift + q + error)


def split(box, axis):
    lo, hi = box[axis]
    mid = (lo + hi) / 2
    return [box[:axis] + [part] + box[axis + 1 :] for part in ((lo, mid), (mid, hi))]


def prove(c, g, box, visit, depth=0, path=(), taylor=True):
    visit[0] += 1
    envelope = denominator_envelope(g, box) if taylor else (*norm_bounds(g, box), None)
    # Any single rival with an everywhere-negative margin rejects the box.
    for rival, row in enumerate(c):
        if bounds(row, box, envelope)[1] < 0:
            return [(path, rival)]
    if depth == 5:
        return None
    axis = max(range(len(box)), key=lambda i: box[i][1] - box[i][0])
    pieces = [
        prove(c, g, b, visit, depth + 1, (*path, (axis, side)), taylor=taylor)
        for side, b in enumerate(split(box, axis))
    ]
    return None if any(p is None for p in pieces) else pieces[0] + pieces[1]


def verify_tree(c, g, box, leaves):
    entries = {tuple(tuple(edge) for edge in path): rival for path, rival in leaves}
    assert len(entries) == len(leaves)
    seen = set()

    def walk(shape, path):
        if path in entries:
            assert (
                bounds(c[entries[path]], shape, denominator_envelope(g, shape))[1] < 0
            )
            seen.add(path)
            return
        axes = {
            p[len(path)][0]
            for p in entries
            if len(p) > len(path) and p[: len(path)] == path
        }
        assert len(axes) == 1
        axis = axes.pop()
        for side, b in enumerate(split(shape, axis)):
            walk(b, (*path, (axis, side)))

    walk(box, ())
    assert seen == set(entries)


def robust_dual(path):
    data = __import__("json").loads(path.read_text())
    slacks = []
    for row in data["affine"]:
        p = row["proof"]
        if not p["infeasible"]:
            continue
        dual = list(map(Q, p["farkas"]))
        a = [list(map(Q, v)) for v in row["A"]]
        residual = sum(abs(dot(col, dual)) for col in zip(*a, strict=True))
        slack = (
            dot(list(map(Q, row["bounds"])), dual)
            - Q(row["coefficient_box"]) * residual
        )
        assert min(dual) >= 0 and slack > 0
        slacks.append(float(slack))
    return slacks


def matrix(model, clean, donor):
    values = []
    hook = model.norm.register_forward_pre_hook(
        lambda _, a: values.append(a[0][0, -1].detach())
    )
    try:
        for ids in (clean, donor):
            model.model(input_ids=model.tensor([ids]), use_cache=False)
    finally:
        hook.remove()
    h, d = (v.double().cpu().numpy() for v in values)
    b = np.linalg.qr(
        np.column_stack((d - h, np.random.default_rng(6201).normal(size=len(h))))
    )[0]
    x = np.column_stack((h, b))
    head = model.head.double().cpu().numpy()
    weight = model.norm.weight.double().cpu().numpy()
    bias = np.zeros(len(head))
    if model.alias == "gpt2":
        x = x - x.mean(0)
        bias = head @ model.norm.bias.double().cpu().numpy()
        eps = model.norm.eps
    else:
        eps = model.norm.variance_epsilon
    g = x.T @ x / len(x)
    g[0, 0] += eps
    return (head * weight) @ x, bias, g, h, b


@torch.no_grad()
def run(output, evidence, device):
    torch.set_num_threads(3)
    reports = []
    for alias in CHECKPOINTS:
        model = Backend(alias, device)
        tok = AutoTokenizer.from_pretrained(snapshot(alias), local_files_only=True)
        for i, (noun, a, b) in enumerate(
            (
                ("weather", "sunny", "rainy"),
                ("color", "red", "blue"),
                ("animal", "cat", "dog"),
                ("metal", "gold", "silver"),
            )
        ):
            clean = f"The {noun} entry is {a}. Repeat the entry:"
            other = f"The {noun} entry is {b}. Repeat the entry:"
            base = tok.encode(clean)
            for word in (a, b):
                original = tok.encode(clean + " " + word)
                assert original[:-1] == base
                target = original[-1]
                c, bias, g, h, space = matrix(model, base, tok.encode(other))

                def logits(v):
                    q = np.r_[1.0, v]
                    return c @ q / np.sqrt(q @ g @ q) + bias

                def margin(v):
                    z = logits(v)
                    return z[target] - np.max(np.delete(z, target))

                budget = 2.0 if i % 2 == 0 else 12.0
                start = perf_counter()
                box = [(-Q(budget), Q(budget))] * 2
                candidates = np.argsort(logits([0, 0]))[-16:]
                candidates = [int(k) for k in candidates if int(k) != target]
                constraint = np.column_stack(
                    (c[target] - c[candidates], bias[target] - bias[candidates] - 0.02)
                )
                rational = [list(map(Q, v)) for v in constraint]
                gram = [list(map(Q, v)) for v in g]
                visited = [0]
                certificate = prove(rational, gram, box, visited)
                certificate_seconds = perf_counter() - start
                if certificate:
                    verify_tree(rational, gram, box, certificate)
                interval_nodes = [0]
                interval_proof = prove(
                    rational, gram, box, interval_nodes, taylor=False
                )
                if interval_proof:
                    verify_tree(rational, gram, box, interval_proof)
                start = perf_counter()
                search = differential_evolution(
                    lambda v: -margin(v),
                    [(-budget, budget)] * 2,
                    seed=81,
                    maxiter=12,
                    popsize=5,
                    polish=False,
                )
                elapsed = perf_counter() - start
                if certificate:
                    assert -search.fun < 0.02
                z = model.head @ model.norm(
                    torch.tensor(
                        h + space @ search.x, device=device, dtype=torch.float32
                    )
                )
                actual = float(
                    z[target] - torch.cat((z[:target], z[target + 1 :])).max()
                )
                assert abs(actual + search.fun) < 0.001
                reports.append(
                    {
                        "model": alias,
                        "weights_sha256": digest(snapshot(alias) / "model.safetensors"),
                        "target": target,
                        "rivals": candidates,
                        "budget": budget,
                        "threshold": 0.02,
                        "gram": g.tolist(),
                        "constraints": constraint.tolist(),
                        "box_proof": certificate,
                        "boxes_visited": visited[0],
                        "interval_only_boxes_visited": interval_nodes[0],
                        "interval_only_certified": interval_proof is not None,
                        "native_witness_coefficients": search.x.tolist(),
                        "native_witness_margin": actual,
                        "optimizer_evaluations": search.nfev,
                        "certificate_seconds": certificate_seconds,
                        "optimizer_seconds": elapsed,
                        "disposition": "infeasible_export"
                        if certificate
                        else "native_witness"
                        if actual >= 0.02
                        else "unresolved",
                    }
                )
    residual = [
        x
        for name in ("geometry", "task-pair")
        for x in robust_dual(evidence / f"local-h3-{name}.json")
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    save(
        output,
        {
            "models": CHECKPOINTS,
            "exact_box_semantics": "serialized binary64 compressed coefficients",
            "cases": reports,
            "exact_rational_affine_dual_slacks": residual,
        },
    )


def verify_export(path):
    from .common import read

    record = read(path)
    total = 0
    for row in record["cases"]:
        if row["box_proof"] is None:
            continue
        box = [(-Q(row["budget"]), Q(row["budget"]))] * 2
        gram = [list(map(Q, r)) for r in row["gram"]]
        constraints = [list(map(Q, r)) for r in row["constraints"]]
        assert len(gram) == 3 and all(len(x) == 3 for x in gram)
        assert all(gram[i][j] == gram[j][i] for i in range(3) for j in range(3))
        a, b, c = gram[1][1], gram[1][2], gram[2][2]
        det = a * c - b * b
        p, q = gram[0][1:]
        assert a > 0 and det > 0
        assert gram[0][0] * det > c * p * p - 2 * b * p * q + a * q * q
        verify_tree(constraints, gram, box, row["box_proof"])
        total += 1
    return total


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--evidence", type=Path, default=Path("evidence"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--verify-export", action="store_true")
    a = p.parse_args()
    if a.verify_export:
        print(f"Verified {verify_export(a.output)} exported box certificates")
    else:
        run(a.output, a.evidence, a.device)
