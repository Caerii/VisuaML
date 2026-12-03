"""Select paired probes that span the terms of a curved score model."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

import evaluate_boundary_anchor_alignment as linear_anchor
import evaluate_nonlinear_boundary_alignment as nonlinear
import evaluate_recurrent_boundary_transfer as fixed


SEEDS = (1801, 1823, 1861, 1877, 1901, 1933, 1973, 1999)
POOL = 96
INITIAL = 12
EXTRA = (1, 2, 3, 4, 6)
COST_POINT = 4


def acquire(current, pool, quadratic):
    base = nonlinear.lift(current, quadratic)[:, 1:]
    offers = nonlinear.lift(pool, quadratic)[:, 1:]
    difference = offers - base.mean(axis=0)
    centered = base-base.mean(axis=0)
    scatter = centered.T @ centered
    updates = scatter + len(base)/(len(base)+1)*difference[:, :, None]*difference[:, None, :]
    values = np.linalg.eigvalsh(updates)
    cutoff = np.maximum(values[:, -1:], 1e-12)*1e-10
    ranks = (values > cutoff).sum(axis=1)
    positive_min = np.take_along_axis(values, (values.shape[1]-ranks).clip(max=values.shape[1]-1)[:, None], axis=1)[:, 0]
    # When several eigenvalues are zero, a worst-eigenvalue-only score
    # cannot distinguish candidates that reveal one missing direction.
    return int(np.lexsort((positive_min, ranks))[-1])


def plan(mode, initial, pool):
    remaining, chosen, times = list(range(len(pool))), [], []
    for _ in range(max(EXTRA)):
        start = perf_counter()
        if mode == "passive":
            local = 0
        else:
            local = acquire(np.vstack((initial, pool[chosen])), pool[remaining], mode == "lifted")
        chosen.append(remaining.pop(local))
        times.append(perf_counter()-start)
    return chosen, np.cumsum(times).tolist()


def trial(kind, order, seed, source_normal):
    rng = np.random.default_rng(seed+23803)
    t1, t2 = fixed.tangent_frame(source_normal)
    frame = np.stack((source_normal, t1, t2))
    shear = rng.uniform(1.15, 1.7)

    def score(x):
        return x @ source_normal + shear*(x @ t1)*(x @ t2)

    def axis_points(count):
        return rng.uniform(-.9, .9, (count, 1))*frame[np.arange(count) % 3]

    calibration = axis_points(INITIAL)
    pool = axis_points(84) if kind == "sparse" else axis_points(POOL)
    if kind == "sparse":
        pool = np.vstack((pool, rng.uniform(-.9, .9, (POOL-len(pool), 3))))
    rng.shuffle(pool)
    audits = rng.uniform(-.9, .9, (nonlinear.AUDIT, 3))
    initial_scores = score(calibration) + rng.normal(0., .02, INITIAL)
    pool_scores = score(pool) + rng.normal(0., .02, POOL)
    audit_scores = score(audits) + rng.normal(0., .02, nonlinear.AUDIT)
    cut = rng.uniform(-.29, .29)
    base = fixed.BASE + rng.normal(0., .01, fixed.BASE.shape)

    def truth(x):
        return fixed.affine(x) @ base + np.maximum(score(x)-cut, 0.)[:, None]**order * np.array([.37, -.24])

    train = rng.uniform(-.85, .85, (28, 3))
    valid = rng.uniform(-.85, .85, (28, 3))
    initial = rng.uniform(-.65, .65, (64, 2))
    labels = truth(train) + rng.uniform(-.002, .002, (len(train), 2))
    val_labels = truth(valid) + rng.uniform(-.002, .002, (len(valid), 2))
    reference = [fixed.rollout(initial, schedule, truth) for schedule in fixed.SCHEDULES]

    def audit(predict):
        with np.errstate(over="ignore", invalid="ignore"):
            output = [fixed.rmse(fixed.rollout(initial, schedule, predict), target)
                      for schedule, target in zip(fixed.SCHEDULES, reference, strict=True)]
        return [x if isfinite(x) else None for x in output]

    (scratch_validation, (scratch_order, axis, threshold, weights)), _ = fixed.fit_bank(
        train, labels, valid, val_labels, fixed.DIRECTIONS)
    scratch = audit(lambda x: fixed.features(x, scratch_order, axis, threshold) @ weights)
    arms = {}
    for mode in ("passive", "raw", "lifted"):
        selections, costs = plan(mode, calibration, pool)
        budgets = {}
        for count in EXTRA:
            indices = selections[:count]
            acquired = np.vstack((calibration, pool[indices]))
            values = np.concatenate((initial_scores, pool_scores[indices]))
            weight, chart = nonlinear.chart_candidate(acquired, values, audits, audit_scores, quadratic=True)
            chart["acquisition_seconds"] = costs[count-1]
            if count == COST_POINT:
                choose = False
                output = scratch
                if chart["admitted"]:
                    center, scale = values.mean(), values.std()
                    predict, _, candidate = nonlinear.fit_receiver(train, labels, valid, val_labels,
                        lambda x: nonlinear.calibrated_score(x, True, weight, center, scale))
                    choose = candidate["validation_rmse"] <= scratch_validation-.0005*bool(scratch_order)
                    if choose:
                        output = audit(predict)
                chart["rollout_rmse"] = output
                chart["reused"] = bool(choose)
            budgets[str(count)] = chart
        arms[mode] = budgets
    return {"pool": kind, "order": order, "seed": seed, "scratch_rollout_rmse": scratch, "arms": arms}


def run(prior):
    direction = np.asarray(json.loads(prior)["source"]["axis"])
    rows = []
    for pool in ("sparse", "confined"):
        rows.extend(trial(pool, order, seed, direction) for seed in SEEDS for order in (1, 2))
        print(pool, len(rows), flush=True)
    return {"format": "visuaml-active-curvature-anchors-v1", "rows": rows, "rollout_budget": COST_POINT,
            "source_sha256": sha256(prior).hexdigest(),
            "chart_runner_sha256": sha256(Path(nonlinear.__file__).read_bytes()).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.source.read_bytes()), indent=2, allow_nan=False)+"\n",
                           encoding="utf-8", newline="\n")
