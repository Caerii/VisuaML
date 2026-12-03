"""Find and time exact affine attractor boxes in unconstrained recurrent cells."""

from argparse import ArgumentParser
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from math import floor, prod
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

import evaluate_recurrent_gate_learning as learning
import evaluate_recurrent_line_regions as original
from visuaml.compiler_lab import recurrent_attractor, recurrent_attractor_numpy, recurrent_line, recurrent_line_numpy
from visuaml.compiler_lab.recurrent_attractor import AttractorRejected, certify_affine_attractor
from visuaml.compiler_lab.recurrent_attractor_numpy import BatchedAttractorReadout
from visuaml.compiler_lab.recurrent_line import RecurrentReLU


SCHEDULES = {"steady": (0,), "alternating": (Q(1, 8), Q(-1, 8))}
BLOCKS = 64
BURN_IN = 32
BATCH = 4096
TOL = 1e-9
ANCHORS = np.array([[.2, .3], [.7, .4], [.5, .5]])


def fused_replay(cell, controls):
    n = len(cell.skip)
    weights = np.asarray((*cell.skip, *cell.gates), dtype=np.float64)
    matrix = np.ascontiguousarray(weights[:, :n].T)
    mix = np.asarray(cell.mix, dtype=np.float64).T
    offsets = np.asarray(controls, dtype=np.float64)[:, None] * weights[:, -2] + weights[:, -1]

    def execute(states):
        for bias in offsets:
            values = states @ matrix + bias
            states = values[:, :n] + np.maximum(values[:, n:], 0.) @ mix
        return states

    return execute


def exact_replay(cell, controls, state):
    for control in controls:
        state = cell.step(state, control)
    return state


def audit_corners(cell, period, cert):
    for signs in product((-1, 1), repeat=len(cert.center)):
        offset = tuple(s * r for s, r in zip(signs, cert.radii, strict=True))
        state = tuple(c + d for c, d in zip(cert.center, offset, strict=True))
        expected = tuple(c + sum(a * d for a, d in zip(row, offset, strict=True))
                         for c, row in zip(cert.center, cert.matrix, strict=True))
        if exact_replay(cell, period, state) != expected:
            raise AssertionError("Corner replay disagreed with the affine certificate.")
        if any(abs(y - c) > r for y, c, r in zip(expected, cert.center, cert.radii, strict=True)):
            raise AssertionError("Corner escaped a certified invariant box.")


def time_pair(direct, guarded, points):
    methods = (direct, guarded)
    timings = ([], [])
    for round_no in range(6):
        for arm in (round_no % 2, 1 - round_no % 2):
            start = perf_counter()
            methods[arm](points)
            timings[arm].append(perf_counter() - start)
    return tuple(median(a) for a in timings)


def benchmark(cell, period, rng):
    warm = fused_replay(cell, period * BURN_IN)
    direct = fused_replay(cell, period * BLOCKS)
    start = perf_counter()
    proposals = []
    for point in warm(ANCHORS):
        try:
            proposals.append(certify_affine_attractor(cell, point, period))
        except AttractorRejected:
            continue
    if not proposals:
        return {"status": "no_certificate", "setup_seconds": perf_counter() - start}
    cert = max(proposals, key=lambda item: prod(item.radii))
    compiled = BatchedAttractorReadout(cert, BLOCKS)
    setup = perf_counter() - start
    audit_corners(cell, period, cert)
    center, radii = np.asarray(cert.center, dtype=np.float64), np.asarray(cert.radii, dtype=np.float64)
    cold = rng.random((BATCH, 2))
    probes = center + rng.uniform(-.99, .99, (BATCH, 2)) * radii
    exact_controls = period * 6
    short = BatchedAttractorReadout(cert, 6)
    exact_points = probes[:24]
    expected = np.array([exact_replay(cell, exact_controls, tuple(Q(float(w)) for w in state))
                         for state in exact_points], dtype=np.float64)
    error = float(np.max(np.abs(short(exact_points) - expected)))
    if error > TOL:
        raise AssertionError("Short matrix power failed its rational replay audit.")
    results = []
    for name, points in (("cold", cold), ("post_burn_in", warm(cold)), ("interior", probes)):
        def guarded(x):
            return compiled(x, fallback=direct)

        accepted = int(compiled.contains(points).sum())
        maximum = float(np.max(np.abs(direct(points) - guarded(points))))
        timings = {}
        if maximum <= TOL:
            native_seconds, guard_seconds = time_pair(direct, guarded, points)
            savings = native_seconds - guard_seconds
            timings = {"native_seconds": native_seconds, "guard_seconds": guard_seconds,
                       "speedup": native_seconds / guard_seconds,
                       "break_even_batches": floor(setup / savings) + 1 if savings > 0 else None}
        results.append({"cohort": name, "accepted": accepted, "states": len(points),
                        "max_difference": maximum, "timing": timings})
    return {"status": "certified", "setup_seconds": setup, "center": [str(x) for x in cert.center],
            "radii": [str(x) for x in cert.radii], "gain": str(cert.gain), "short_exact_error": error,
            "center_approx_at_1e_10": cert.gain**BLOCKS * max(cert.radii) <= Q(1, 10**10),
            "positive_proposals": len(proposals), "results": results}


def run(prior):
    torch.set_num_threads(2)
    rng = np.random.default_rng(28031)
    rows = []

    def evaluate(cell, **scope):
        for schedule, period in SCHEDULES.items():
            result = benchmark(cell, period, rng)
            rows.append({**scope, "schedule": schedule, "steps": len(period) * BLOCKS, **result})
        print(scope, [x["status"] for x in rows[-len(SCHEDULES):]], flush=True)

    for model in json.loads(prior)["learned"]:
        weights = {key: [[Q(w) for w in row] for row in rows] for key, rows in model["weights"].items()}
        evaluate(RecurrentReLU(**weights), training="archived-default",
                 **{key: model[key] for key in ("family", "width", "seed")})
    for family in ("contracting", "folding"):
        for width in original.WIDTHS:
            for seed in learning.SEEDS:
                learned, history, _ = learning.train(family, width, seed, "centered")
                evaluate(learned.exact(), training="centered", family=family, width=width, seed=seed,
                         one_step_rmse=history[-1]["validation_rmse"])
    return {"format": "visuaml-recurrent-attractors-v1", "prior_sha256": sha256(prior).hexdigest(),
            "hashes": {Path(file).name: sha256(Path(file).read_bytes()).hexdigest() for file in
                       (__file__, recurrent_attractor.__file__, recurrent_attractor_numpy.__file__,
                        recurrent_line.__file__, recurrent_line_numpy.__file__, learning.__file__, original.__file__)},
            "numpy": np.__version__, "torch": torch.__version__, "blocks": BLOCKS, "burn_in_blocks": BURN_IN,
            "tolerance": TOL, "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"), "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.prior.read_bytes())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
