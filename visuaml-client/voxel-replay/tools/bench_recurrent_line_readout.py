"""Measure when a compiled final-state readout repays its construction cost."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from math import floor
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
import torch

import evaluate_recurrent_gate_learning as learning
import evaluate_recurrent_line_regions as original

from visuaml.compiler_lab import recurrent_line, recurrent_line_numpy
from visuaml.compiler_lab.recurrent_line import Affine, RecurrentReLU, RegionLimitExceeded, restrict_schedule
from visuaml.compiler_lab.recurrent_line_numpy import BatchedLineReadout


SCHEDULES = {
    "steady": (0,) * 8,
    "alternating": (Fraction(1, 8), Fraction(-1, 8)) * 4,
    "shifted": tuple(Fraction(x, 32) for x in (8, 10, 7, -9, -10, -8, 8, 10)),
}
LINES = {
    "forward": (Affine(1, 0), Affine(Fraction(1, 5), Fraction(1, 16))),
    "reverse": (Affine(-1, 1), Affine(Fraction(-1, 10), Fraction(5, 16))),
}
MAX_REGIONS = 1024
TOLERANCE = 1e-10
BATCH_SIZES = (1, 64, 4096)


def direct_readout(cell, line, controls):
    """Fuse all gate and skip inputs, and precompute schedule-dependent biases."""
    width = len(line)
    weights = np.asarray((*cell.skip, *cell.gates), dtype=np.float64)
    mix = np.asarray(cell.mix, dtype=np.float64).T
    offsets = np.asarray(controls, dtype=np.float64)[:, None] * weights[:, -2] + weights[:, -1]
    matrix = np.ascontiguousarray(weights[:, :width].T)
    initial_slope = np.array([float(a.slope) for a in line])
    initial_offset = np.array([float(a.offset) for a in line])

    def evaluate(points):
        state = points[:, None] * initial_slope + initial_offset
        for bias in offsets:
            values = state @ matrix + bias
            state = values[:, :width] + np.maximum(values[:, width:], 0.) @ mix
        return state

    return evaluate


def compare(direct, compiled, points):
    functions = (direct, compiled)
    for execute in functions:
        execute(points)
    repeats = max(8, min(128, 16384 // len(points)))
    samples = ([], [])
    for block in range(8):
        for arm in (block % 2, 1 - block % 2):
            execute = functions[arm]
            start = perf_counter()
            for _ in range(repeats):
                execute(points)
            samples[arm].append((perf_counter() - start) / repeats)
    return tuple(median(arm) for arm in samples)


def benchmark(case, cell, line, schedule, rng):
    direct = direct_readout(cell, line, schedule)
    build_times = []
    for _ in range(3):
        start = perf_counter()
        try:
            restriction = restrict_schedule(cell, line, schedule, max_regions=MAX_REGIONS)
        except RegionLimitExceeded as exc:
            return {**case, "status": "region_limit", "stopped_at_step": exc.step,
                    "build_seconds": perf_counter() - start}
        compiled = BatchedLineReadout(restriction)
        build_times.append(perf_counter() - start)
    boundaries = np.array([float(region.lower) for region in restriction.regions])
    probes = np.clip(np.concatenate((rng.random(128), boundaries, np.nextafter(boundaries, -np.inf),
                                    np.nextafter(boundaries, np.inf), [1.])), 0., 1.)
    exact = np.array([restriction(Fraction(float(t))) for t in probes], dtype=np.float64)
    native_error = float(np.max(np.abs(direct(probes) - exact)))
    compiled_error = float(np.max(np.abs(compiled(probes) - exact)))
    if max(native_error, compiled_error) > TOLERANCE:
        raise RuntimeError(f"Readout audit failed for {case}: {native_error=}, {compiled_error=}")
    build = median(build_times)
    timing = []
    for size in BATCH_SIZES:
        points = rng.random(size)
        if not np.allclose(direct(points), compiled(points), rtol=0., atol=TOLERANCE):
            raise RuntimeError(f"Timed batch audit failed for {case}, batch size {size}.")
        native_seconds, compiled_seconds = compare(direct, compiled, points)
        saving = native_seconds - compiled_seconds
        timing.append({"batch_size": size, "native_seconds": native_seconds, "compiled_seconds": compiled_seconds,
                       "speedup": native_seconds / compiled_seconds,
                       "break_even_batches": floor(build / saving) + 1 if saving > 0 else None})
    return {**case, "status": "audited", "regions": len(restriction.regions),
            "peak_gate_regions": max(count.gate_regions for count in restriction.counts), "probes": len(probes),
            "native_error": native_error, "compiled_error": compiled_error, "build_seconds": build, "timing": timing}


def run(prior):
    rows = []
    rng = np.random.default_rng(85179)

    def measure(model, cell):
        for name, line in LINES.items():
            for schedule, controls in SCHEDULES.items():
                rows.append(benchmark({**model, "line": name, "schedule": schedule}, cell, line, controls, rng))
        print(model, flush=True)

    for model in json.loads(prior)["learned"]:
        weights = {name: [[Fraction(w) for w in row] for row in values] for name, values in model["weights"].items()}
        case = {k: model[k] for k in ("family", "width", "seed")}
        measure({**case, "training": "archived-default"}, RecurrentReLU(**weights))
    torch.set_num_threads(2)
    for family in ("folding", "contracting"):
        for width in original.WIDTHS:
            for seed in learning.SEEDS:
                model, history, _ = learning.train(family, width, seed, "centered")
                measure({"family": family, "width": width, "seed": seed, "training": "centered",
                         "one_step_rmse": history[-1]["validation_rmse"]}, model.exact())
    fold = RecurrentReLU(((2, 0, 0),), ((1, 0, Fraction(-1, 2)),), ((-4,),))
    for depth in (6, 10, 14):
        rows.append(benchmark({"family": "exact-fold", "depth": depth}, fold, (Affine(1, 0),), (0,) * depth, rng))
    return {"format": "visuaml-recurrent-line-readout-v1", "prior_sha256": sha256(prior).hexdigest(),
            "hashes": {Path(file).name: sha256(Path(file).read_bytes()).hexdigest()
                       for file in (__file__, recurrent_line.__file__, recurrent_line_numpy.__file__,
                                    learning.__file__, original.__file__)},
            "max_regions": MAX_REGIONS, "absolute_audit_tolerance": TOLERANCE,
            "numpy": np.__version__, "torch": torch.__version__, "torch_training_threads": torch.get_num_threads(),
            "python": platform.python_version(), "platform": platform.platform(),
            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"), "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.prior.read_bytes())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
