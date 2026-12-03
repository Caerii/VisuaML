"""Compare block reuse against whole-run readouts and a known closed form."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import floor
from pathlib import Path
from time import perf_counter

import numpy as np

import bench_closed_recurrent_blocks as bench
from bench_recurrent_line_readout import compare
from visuaml.compiler_lab.recurrent_line import Affine, RecurrentReLU, restrict_schedule
from visuaml.compiler_lab.recurrent_line_numpy import BatchedLineReadout
from visuaml.compiler_lab.recurrent_period import compile_closed_line_block
from visuaml.compiler_lab.recurrent_period_numpy import BatchedClosedLineBlock


def crossover(fixed_a, seconds_a, fixed_b, seconds_b):
    saving = seconds_a - seconds_b
    return max(1, floor((fixed_b - fixed_a) / saving) + 1) if saving > 0 else None


def run(prior):
    receipt = json.loads(prior)
    horizon = receipt["horizon"]
    points = np.random.default_rng(91819).random(4096)
    rows = []
    for source in receipt["rows"]:
        if source["family"] != "contracting":
            continue
        knots = np.linspace(0., 1., source["width"] + 1)
        cell = bench.learned_cell(knots, source["knots"])
        schedule = (0, 1) * (horizon // 2)
        start = perf_counter()
        whole = BatchedLineReadout(restrict_schedule(cell, bench.LIFT, schedule, max_regions=receipt["region_limit"]))
        whole_setup = perf_counter() - start
        start = perf_counter()
        short = BatchedClosedLineBlock(compile_closed_line_block(cell, bench.LIFT, schedule[:4]))
        short_setup = perf_counter() - start

        def repeated(t):
            return short(t, horizon // 4)

        gap = float(np.max(np.abs(whole(points) - repeated(points))))
        if gap > receipt["endpoint_tolerance"]:
            raise RuntimeError("Whole-run and repeated readouts disagree.")
        short_time, whole_time = compare(repeated, whole, points)
        rows.append({"width": source["width"], "seed": source["seed"], "max_gap": gap,
                     "repeat_setup": short_setup, "whole_setup": whole_setup,
                     "repeat_seconds": short_time, "whole_seconds": whole_time,
                     "whole_wins_from_batches": crossover(short_setup, short_time, whole_setup, whole_time)})
    fold = RecurrentReLU(((2, 0, 0),), ((1, 0, -.5),), ((-4,),))
    compiled = BatchedClosedLineBlock(compile_closed_line_block(fold, (Affine(1, 0),), (0,) * 4))

    def repeated_fold(t):
        return compiled(t, horizon // 4)

    def exact_fold_formula(t):
        phase = np.remainder(np.ldexp(t, horizon), 2.)
        return np.minimum(phase, 2. - phase)[:, None]

    if not np.array_equal(repeated_fold(points), exact_fold_formula(points)):
        raise RuntimeError("The closed-form folding readout disagrees with block reuse.")
    block_time, formula_time = compare(repeated_fold, exact_fold_formula, points)
    return {"format": "visuaml-closed-recurrent-baselines-v1", "batch": len(points),
            "prior_sha256": sha256(prior).hexdigest(), "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "contracting": rows, "fold": {"bitwise_equal": True, "repeat_seconds": block_time,
                                         "formula_seconds": formula_time}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.prior.read_bytes())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
