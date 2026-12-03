"""Compare active anchor selection with passive sampling at equal pair budgets."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

import evaluate_boundary_anchor_alignment as anchors
import evaluate_recurrent_boundary_transfer as fixed
from evaluate_adaptive_boundary_transfer import SCALE


SEEDS = (1201, 1231, 1277, 1301, 1327, 1373, 1409, 1451)
POOLS = ("broad", "sparse", "confined")
ADDITIONS = 4
SCRATCH_BANK = fixed.DIRECTIONS


def acquisition(points, candidates):
    """Pick the query giving the best worst-direction centered scatter."""
    center = points.mean(axis=0)
    shifted = points-center
    scatter = shifted.T @ shifted
    offers = candidates-center
    updated = scatter + len(points)/(len(points)+1) * offers[:, :, None]*offers[:, None, :]
    return int(np.linalg.eigvalsh(updated)[:, 0].argmax())


def drop_direction(points, normal):
    return points - (points @ normal)[:, None]*normal


def select_pairs(initial, pool, active):
    available = list(range(len(pool)))
    selected = []
    seconds = []
    for _ in range(ADDITIONS):
        started = perf_counter()
        if active:
            points = np.vstack((initial, pool[selected]))
            local = acquisition(points, pool[available])
        else:
            local = 0
        selected.append(available.pop(local))
        seconds.append(perf_counter()-started)
    return selected, np.cumsum(seconds).tolist()


def measured_search(train, labels, valid, expected, bank, initial, truth):
    started = perf_counter()
    (_, (order, axis, cut, coefficients)), count = fixed.fit_bank(train, labels, valid, expected, bank)
    seconds = perf_counter()-started

    def fitted(points):
        return fixed.features(points, order, axis, cut) @ coefficients

    with np.errstate(over="ignore", invalid="ignore"):
        error = [fixed.rmse(fixed.rollout(initial, schedule, fitted), fixed.rollout(initial, schedule, truth))
                 for schedule in fixed.SCHEDULES]
    return {"order": order, "fit_count": count, "search_seconds": seconds,
            "rollout_rmse": [x if isfinite(x) else None for x in error]}


def evaluate(seed, order, pool_type, source_axis):
    rng = np.random.default_rng(seed+79001)
    mapping, placement, gate, offset = anchors.chart(source_axis, rng)
    normal = fixed.unit(rng.normal(size=3))
    initial_anchors = drop_direction(rng.normal(0., SCALE, (6, 3)), normal)
    pool = rng.normal(0., SCALE, (96, 3))
    if pool_type == "sparse":
        pool[:90] = drop_direction(pool[:90], normal)
    elif pool_type == "confined":
        pool = drop_direction(pool, normal)
    rng.shuffle(pool)
    withheld = rng.normal(0., SCALE, (16, 3))
    support = drop_direction(rng.normal(0., SCALE, (16, 3)), normal)

    def observe(points):
        return anchors.ambient_state(points, mapping, placement, offset, rng)

    initial_truth, withheld_truth, support_truth = map(observe, (initial_anchors, withheld, support))
    # Generate the hidden pool outcomes once so that shared requests observe
    # the same noise. An acquisition receives only its selected rows.
    hidden_pool = observe(pool)
    oracle = fixed.unit(mapping.T @ source_axis)
    teacher_axis = fixed.unit(mapping.T @ fixed.PARENT_GATE)
    threshold = rng.uniform(-.29, .29)
    weights = np.vstack((fixed.BASE + rng.normal(0., .012, fixed.BASE.shape), np.array([.38, -.24])))
    train = rng.normal(0., SCALE, (24, 3))
    valid = rng.normal(0., SCALE, (24, 3))
    initial_state = rng.uniform(-.66, .66, (64, 2))

    def truth(points):
        return fixed.features(points, order, teacher_axis, threshold) @ weights

    labels = truth(train) + rng.uniform(-.002, .002, (len(train), 2))
    valid_labels = truth(valid) + rng.uniform(-.002, .002, (len(valid), 2))
    search_args = (train, labels, valid, valid_labels)
    baseline = measured_search(*search_args, SCRATCH_BANK, initial_state, truth)
    outcomes = {}
    for name, is_active in (("passive", False), ("active", True)):
        chosen, spends = select_pairs(initial_anchors, pool, is_active)
        budgets = {}
        for count in (1, 2, 4):
            indices = chosen[:count]
            points = np.vstack((initial_anchors, pool[indices]))
            responses = np.vstack((initial_truth, hidden_pool[indices]))
            axis, diagnostics = anchors.fit_anchor_gate(points, responses, gate, withheld, withheld_truth,
                                                        support, support_truth)
            budgets[str(count)] = {"alignment": float(abs(axis @ oracle)), "chart": diagnostics,
                                   "acquisition_seconds": spends[count-1]}
            if count == 2:
                accepted = diagnostics["admitted"]
                selected = measured_search(*search_args, fixed.neighbors(axis), initial_state, truth) if accepted else baseline
                budgets[str(count)]["policy"] = {**selected, "reused": accepted,
                                                 "seconds": selected["search_seconds"]+spends[count-1]+diagnostics["chart_decision_seconds"]}
        outcomes[name] = budgets
    return {"seed": seed, "order": order, "pool": pool_type, "scratch": baseline, "arms": outcomes}


def run(prior):
    source_axis = np.asarray(json.loads(prior)["source"]["axis"])
    rows = []
    for pool in POOLS:
        rows.extend(evaluate(seed, order, pool, source_axis) for order in (1, 2) for seed in SEEDS)
        print(pool, len(rows), flush=True)
    return {"format": "visuaml-active-boundary-anchors-v1", "rows": rows,
            "initial_pairs": 6, "candidate_pool": 96, "audit_pairs": 16,
            "source_sha256": sha256(prior).hexdigest(),
            "alignment_runner_sha256": sha256(Path(anchors.__file__).read_bytes()).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.source.read_bytes()), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
