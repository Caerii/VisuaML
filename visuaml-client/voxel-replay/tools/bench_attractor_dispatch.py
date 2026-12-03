"""Measure cold-start checkpoint dispatch including native prefix and tail work."""

from argparse import ArgumentParser
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import floor, prod
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

import bench_recurrent_attractors as attractors
import evaluate_recurrent_gate_learning as learning
from visuaml.compiler_lab import recurrent_attractor_numpy
from visuaml.compiler_lab.recurrent_attractor import AttractorRejected, certify_affine_attractor
from visuaml.compiler_lab.recurrent_attractor_numpy import GuardedAttractorReplay
from visuaml.compiler_lab.recurrent_line import RecurrentReLU


PLANS = {"entry_only": (0,), "one_late": (8,), "halfway": (32,), "progressive": (0, 1, 2, 4, 8, 16, 32)}
BLOCKS = attractors.BLOCKS
BATCH = attractors.BATCH
REUSE_HORIZON = 20
TIMING_REPEATS = 5


def native_cache(cell, period):
    lengths = {BLOCKS}
    for checkpoints in PLANS.values():
        marks = (0, *checkpoints, BLOCKS)
        lengths.update(b - a for a, b in zip(marks[:-1], marks[1:], strict=True) if b > a)
    functions = {count: attractors.fused_replay(cell, period * count) for count in lengths}
    return lambda states, periods: functions[periods](states)


def find_certificate(native, cell, period):
    proposal = attractors.fused_replay(cell, period * attractors.BURN_IN)
    certificates = []
    for point in proposal(attractors.ANCHORS):
        try:
            certificates.append(certify_affine_attractor(cell, point, period))
        except AttractorRejected:
            continue
    if not certificates:
        return None, {}
    cert = max(certificates, key=lambda cert: prod(cert.radii))
    compiled = {name: GuardedAttractorReplay(cert, BLOCKS, checkpoints, native)
                for name, checkpoints in PLANS.items()}
    return cert, compiled


def measure(compiled, native, states, rng):
    def direct(batch):
        return native(batch, BLOCKS)

    reference = direct(states)
    methods = {"direct": direct}
    max_error = {}
    for name, arm in compiled.items():
        max_error[name] = float(np.max(np.abs(reference - arm(states))))
        if max_error[name] <= attractors.TOL:
            methods[name] = arm
    samples = {name: [] for name in methods}
    for _ in range(TIMING_REPEATS):
        for name in rng.permutation(list(methods)):
            start = perf_counter()
            methods[name](states)
            samples[name].append(perf_counter() - start)
    return {name: median(times) for name, times in samples.items()}, max_error


def measure_work(cert, native, states, name):
    blocks = 0

    def counted(batch, periods):
        nonlocal blocks
        blocks += len(batch) * periods
        return native(batch, periods)

    if name == "direct":
        return len(states) * BLOCKS
    GuardedAttractorReplay(cert, BLOCKS, PLANS[name], counted)(states)
    return blocks


def evaluate(cell, period, rng):
    setup_start = perf_counter()
    native = native_cache(cell, period)
    cert, compiled = find_certificate(native, cell, period)
    setup = perf_counter() - setup_start
    if cert is None:
        return {"status": "no_certificate", "certificate_seconds": setup}
    validation = rng.random((BATCH, len(cell.skip)))
    selection_start = perf_counter()
    dev_times, dev_errors = measure(compiled, native, validation, rng)
    selection = perf_counter() - selection_start
    adaptive_cost = setup + selection
    chosen = min(dev_times, key=lambda m: dev_times[m] + (0. if m == "direct" else adaptive_cost / REUSE_HORIZON))
    heldout = rng.random((BATCH, len(cell.skip)))
    shifted = rng.uniform(-1.5, 2.5, heldout.shape)
    results = []
    for name, states in (("unit_square", heldout), ("wide_square", shifted)):
        times, numerical_gaps = measure(compiled, native, states, rng)
        passed = chosen in times
        selected_delta = times["direct"] - times[chosen] if passed else 0.
        comparison = {}
        for plan in times:
            native_rows = measure_work(cert, native, states, plan)
            saving = times["direct"] - times[plan]
            comparison[plan] = {"seconds": times[plan], "speedup": times["direct"] / times[plan],
                                "native_row_blocks": native_rows,
                                "break_even_batches": floor(setup / saving) + 1 if saving > 0 else None}
        results.append({"distribution": name, "plans": comparison, "numerical_gaps": numerical_gaps,
                        "selected_numerical_pass": passed,
                        "selected_break_even_batches": floor(adaptive_cost / selected_delta) + 1 if selected_delta > 0 else None,
                        "selected_total_speedup_at_horizon": (REUSE_HORIZON * times["direct"] /
                        (adaptive_cost + REUSE_HORIZON * times[chosen])) if passed else None})
    return {"status": "certified", "certificate_seconds": setup, "selection_seconds": selection,
            "selected_plan": chosen, "validation_seconds": dev_times, "validation_errors": dev_errors,
            "results": results}


def run(archive, reference):
    torch.set_num_threads(2)
    rng = np.random.default_rng(72903)
    expected = {(x["training"], x["family"], x["width"], x["seed"], x["schedule"]): x["status"]
                for x in json.loads(reference)["rows"]}
    rows = []

    def record(cell, training, family, width, seed):
        scope = {"training": training, "family": family, "width": width, "seed": seed}
        for name, period in attractors.SCHEDULES.items():
            result = evaluate(cell, period, rng)
            if result["status"] != expected[training, family, width, seed, name]:
                raise AssertionError("The prospectively rebuilt certificate changed.")
            rows.append({**scope, "schedule": name, **result})
        print(scope, [r.get("selected_plan", r["status"]) for r in rows[-2:]], flush=True)

    for model in json.loads(archive)["learned"]:
        weights = {key: [[Q(w) for w in row] for row in values] for key, values in model["weights"].items()}
        record(RecurrentReLU(**weights), "archived-default", model["family"], model["width"], model["seed"])
    for family in ("contracting", "folding"):
        for width in (2, 4):
            for seed in learning.SEEDS:
                model, _, _ = learning.train(family, width, seed, "centered")
                record(model.exact(), "centered", family, width, seed)
    return {"format": "visuaml-attractor-dispatch-v1", "archive_sha256": sha256(archive).hexdigest(),
            "prior_sha256": sha256(reference).hexdigest(),
            "hashes": {Path(p).name: sha256(Path(p).read_bytes()).hexdigest() for p in
                       (__file__, recurrent_attractor_numpy.__file__, attractors.__file__, learning.__file__)},
            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"), "reuse_horizon": REUSE_HORIZON,
            "blocks": BLOCKS, "batch_size": BATCH, "checkpoints": PLANS,
            "numerical_tolerance": attractors.TOL, "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.archive.read_bytes(), args.reference.read_bytes())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
