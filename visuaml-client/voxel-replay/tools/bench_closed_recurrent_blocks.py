"""Measure reusable affine-line blocks on long periodic recurrent workloads."""

from argparse import ArgumentParser
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import floor
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

import bench_recurrent_line_readout as line_bench
from visuaml.compiler_lab import recurrent_line, recurrent_line_numpy, recurrent_period, recurrent_period_numpy
from visuaml.compiler_lab.recurrent_line import Affine, RecurrentReLU, RegionLimitExceeded, restrict_schedule
from visuaml.compiler_lab.recurrent_period import LineClosureError, compile_closed_line_block
from visuaml.compiler_lab.recurrent_period_numpy import BatchedClosedLineBlock


MAX_REGIONS = 256
ENDPOINT_TOLERANCE = 1e-8
HORIZON = 48
BATCHES = (1, 64, 4096)
BLOCK_CYCLES = (1, 2, 3, 4)
LIFT = (Affine(1, 0), Affine(Q(1, 2), Q(1, 8)), Affine(Q(-1, 4), Q(3, 4)))


def target(t, family, phase):
    center = .375 if phase == 0 else .625
    triangle = np.minimum(t / center, (1. - t) / (1. - center))
    if family == "folding":
        return .10 + .73 * triangle
    return .32 + .28 * t + .16 * triangle


def train_knots(family, width, seed):
    """Learn knot heights on each phase and project them to the invariant range."""
    rng = np.random.default_rng(seed)
    knots = np.linspace(0., 1., width + 1)

    def design(t):
        return np.maximum(1. - width * np.abs(t[:, None] - knots), 0.)

    models, errors, linear_errors = [], [], []
    for phase in (0, 1):
        points = rng.random(512)
        labels = target(points, family, phase)
        design_matrix = design(points)
        gram = design_matrix.T @ design_matrix / len(points)
        signal = design_matrix.T @ labels / len(points)
        values = rng.uniform(.2, .8, len(knots))
        for _ in range(240):
            values = np.clip(values - 2. * (gram @ values - signal), .02, .98)
        holdout = rng.random(512)
        expected = target(holdout, family, phase)
        slope, offset = np.polyfit(points, labels, 1)
        errors.append(float(np.sqrt(np.mean((design(holdout) @ values - expected)**2))))
        linear_errors.append(float(np.sqrt(np.mean((slope*holdout + offset - expected)**2))))
        models.append(values)
    return knots, models, errors, linear_errors


def learned_cell(knots, phases):
    """Encode the two learned maps as one declared three-coordinate recurrent cell."""
    domain = [Q(float(t)) for t in (*knots, *(2. + knots))]
    heights = [Q(float(y)) for phase in phases for y in phase]
    slopes = [(q - p) / (b - a) for a, b, p, q in zip(domain[:-1], domain[1:], heights[:-1], heights[1:], strict=True)]
    changes = [b - a for a, b in zip(slopes[:-1], slopes[1:], strict=True)]
    # On LIFT, this affine preactivation is t + 2u.
    axis = (Q(1, 2), Q(1), Q(0), Q(2), Q(-1, 8))
    gates = [(*axis[:-1], axis[-1] - cut) for cut in domain[1:-1]]
    skip, mix = [], []
    for coord in LIFT:
        row = [coord.slope * slopes[0] * a for a in axis]
        row[-1] += coord(heights[0])
        skip.append(row)
        mix.append([coord.slope * kink for kink in changes])
    return RecurrentReLU(skip, gates, mix)


def exact_replay(cell, line, controls, parameter):
    state = tuple(a(parameter) for a in line)
    for u in controls:
        state = cell.step(state, u)
    return state


def build(cell, line, controls):
    times = []
    for _ in range(3):
        start = perf_counter()
        try:
            block = compile_closed_line_block(cell, line, controls, max_regions=MAX_REGIONS)
        except RegionLimitExceeded as exc:
            return None, None, {"status": "region_limit", "stopped_at_step": exc.step,
                                "setup_seconds": perf_counter() - start}
        runtime = BatchedClosedLineBlock(block)
        times.append(perf_counter() - start)
    return block, runtime, {"status": "audited", "setup_seconds": median(times),
                            "regions": len(block.readout.regions), "gain_bound": float(block.lipschitz_bound)}


def benchmark(cell, line, period, rng):
    schedule = period * (HORIZON // len(period))
    direct = line_bench.direct_readout(cell, line, schedule)
    pts = rng.random(25)
    pts = np.concatenate(([0., 1.], pts, [.125, .375, .5, .625, .875]))
    exact = np.array([exact_replay(cell, line, schedule, Q(float(x))) for x in pts], dtype=np.float64)
    native_error = float(np.max(np.abs(direct(pts) - exact)))
    start = perf_counter()
    try:
        full = restrict_schedule(cell, line, schedule, max_regions=MAX_REGIONS)
        full_build = {"status": "completed", "regions": len(full.regions)}
    except RegionLimitExceeded as exc:
        full_build = {"status": "region_limit", "stopped_at_step": exc.step}
    full_build["setup_seconds"] = perf_counter() - start

    results = []
    workloads = [rng.random(size) for size in BATCHES]
    for cycles in BLOCK_CYCLES:
        controls = period * cycles
        repeats = HORIZON // len(controls)
        block, runtime, result = build(cell, line, controls)
        result.update(block_steps=len(controls), repeats=repeats)
        results.append(result)
        if block is None:
            continue
        for value in pts:
            t = Q(float(value))
            actual = block.readout(t)[0]
            if tuple(a(actual) for a in line) != exact_replay(cell, line, controls, t):
                raise AssertionError("Certified block disagreed with a rational state transition.")

        def execute(points):
            return runtime(points, repeats)

        error = float(np.max(np.abs(execute(pts) - exact)))
        difference = max(float(np.max(np.abs(execute(points) - direct(points)))) for points in workloads)
        result.update(max_exact_error=error, max_native_difference=difference)
        if max(error, difference, native_error) > ENDPOINT_TOLERANCE:
            result["status"] = "numeric_rejection"
            continue
        timing = []
        for points in workloads:
            baseline, compiled = line_bench.compare(direct, execute, points)
            savings = baseline - compiled
            timing.append({"batch": len(points), "native_seconds": baseline, "compiled_seconds": compiled,
                           "speedup": baseline / compiled,
                           "break_even_batches": floor(result["setup_seconds"] / savings) + 1 if savings > 0 else None})
        result["timing"] = timing
    return {"native_exact_error": native_error, "full_build": full_build, "blocks": results, "exact_probes": len(pts)}


def run(prior):
    rng = np.random.default_rng(55753)
    archive = []
    for model in json.loads(prior)["learned"]:
        weights = {name: [[Q(w) for w in row] for row in values] for name, values in model["weights"].items()}
        try:
            compile_closed_line_block(RecurrentReLU(**weights), (Affine(1, 0), Affine(Q(1, 5), Q(1, 16))), (0, 0))
            outcome = "closed"
        except LineClosureError as exc:
            outcome = str(exc)
        archive.append({**{k: model[k] for k in ("family", "width", "seed")}, "outcome": outcome})

    fold = RecurrentReLU(((2, 0, 0),), ((1, 0, Q(-1, 2)),), ((-4,),))
    rows = [{"family": "exact-fold", **benchmark(fold, (Affine(1, 0),), (0,), rng)}]
    for family in ("contracting", "folding"):
        for width in (4, 8):
            for seed in (41, 113):
                knots, phases, errors, linear_errors = train_knots(family, width, seed)
                case = {"family": family, "width": width, "seed": seed, "knots": [a.tolist() for a in phases],
                        "validation_rmse": errors, "linear_validation_rmse": linear_errors}
                rows.append({**case, **benchmark(learned_cell(knots, phases), LIFT, (0, 1), rng)})
                print(family, width, seed, flush=True)
    return {"format": "visuaml-closed-recurrent-blocks-v1", "prior_sha256": sha256(prior).hexdigest(),
            "hashes": {Path(file).name: sha256(Path(file).read_bytes()).hexdigest()
                       for file in (__file__, line_bench.__file__, recurrent_line.__file__, recurrent_line_numpy.__file__,
                                    recurrent_period.__file__, recurrent_period_numpy.__file__)},
            "numpy": np.__version__, "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "horizon": HORIZON, "region_limit": MAX_REGIONS,
            "endpoint_tolerance": ENDPOINT_TOLERANCE, "archived_closure": archive, "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.prior.read_bytes())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
