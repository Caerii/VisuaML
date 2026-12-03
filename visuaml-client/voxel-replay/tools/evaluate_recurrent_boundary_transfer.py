"""Transfer a learned boundary direction into a blind receiver feature search."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluate_piecewise_motif_discovery import DIRECTIONS, affine
from evaluate_recurrent_gate_learning import samples, train


CHART = np.array([[.6, -.8, 0.], [.8, .6, 0.], [0., 0., 1.]])
PARENT_GATE = np.array([1., .16, -.22])
BASE = np.array([[.04, -.02], [.41, .11], [-.11, .42], [.16, -.14]])
REGIMES = ("shifted", "tilted", "unrelated")
BUDGETS = (24, 72)
THRESHOLDS = np.linspace(-.42, .42, 9)
SEEDS = (103, 127, 157, 193, 227, 263, 307, 349)
SCHEDULES = (np.array([.2, -.5, .6, -.1, .2, -.5, .6, -.1]),
             np.array([-.68, -.62, -.5, .7, .64, .53, .55, -.68]))


def unit(x):
    return x / np.linalg.norm(x)


def tangent_frame(axis):
    _, _, right = np.linalg.svd(axis.reshape(1, -1), full_matrices=True)
    return right[1:]


def neighbors(axis):
    first, second = tangent_frame(axis)
    offsets = [a*first+b*second for a in (-.22, 0., .22) for b in (-.22, 0., .22)]
    return [unit(axis + delta) for delta in offsets]


def select_source(receipt):
    candidates = (row for row in receipt["models"] if row["family"] == "folding" and row["arm"] != "known_gate")
    winner = min(candidates, key=lambda row: row["history"][-1]["validation_rmse"])
    model, history, seconds = train(winner["family"], winner["width"], winner["seed"], winner["arm"])
    if abs(history[-1]["validation_rmse"] - winner["history"][-1]["validation_rmse"]) > 1e-7:
        raise RuntimeError("Source validation error did not reproduce the source receipt.")
    points = samples(torch.Generator().manual_seed(1005), 2048).double()
    share = (model.gate(points) > 0).double().mean(0)
    norm = model.gate.weight.norm(dim=1)
    readout_norm = model.mix.weight.norm(dim=0)
    influence = share*(1-share)*norm*readout_norm
    gate = int(influence.argmax())
    if float(influence[gate]) <= 0:
        raise RuntimeError("Source contains no switching gate on the calibration distribution.")
    axis = unit(model.gate.weight[gate].detach().numpy())
    return axis, {k: winner[k] for k in ("family", "width", "seed", "arm")} | {
        "validation_rmse": history[-1]["validation_rmse"], "training_seconds": seconds,
        "gate": gate, "active_share": float(share[gate]), "axis": axis.tolist(),
    }


def features(x, order=0, axis=None, threshold=0.):
    design = affine(x)
    if order:
        z = np.maximum(x @ axis - threshold, 0.)
        design = np.column_stack((design, z**order))
    return design


def teacher_parameters(family, seed):
    rng = np.random.default_rng(seed + 60003)
    axis = unit(CHART.T @ PARENT_GATE)
    if family == "tilted":
        axis = unit(axis + rng.uniform(.17, .36)*tangent_frame(axis)[seed % 2])
    if family == "unrelated":
        tangent = tangent_frame(axis)
        angle = rng.uniform(0., 2*np.pi)
        axis = np.cos(angle)*tangent[0] + np.sin(angle)*tangent[1]
    threshold = rng.uniform(-.31, .31)
    base = BASE + rng.normal(0., .025, BASE.shape)
    amplitude = rng.uniform(.31, .46) * np.array([1., -.65])
    if family == "unrelated":
        amplitude *= 1.03
    return axis, threshold, np.vstack((base, amplitude))


def fit_model(train, labels, valid, expected, order=0, axis=None, threshold=0.):
    design = features(train, order, axis, threshold)
    gram = design.T @ design
    weights = np.linalg.solve(gram + 1e-7*np.eye(len(gram)), design.T @ labels)
    residual = features(valid, order, axis, threshold) @ weights - expected
    return float(np.square(residual).mean()**.5) + .0005*bool(order), (order, axis, threshold, weights)


def fit_bank(train, labels, valid, expected, directions):
    base = (train, labels, valid, expected)
    best = fit_model(*base)
    for direction in directions:
        for sign in (-1, 1):
            for threshold in THRESHOLDS:
                for order in (1, 2):
                    tested = fit_model(*base, order, sign*direction, threshold)
                    if tested[0] < best[0]:
                        best = tested
    # Equal local refinement budget after the dictionary search. A global winner
    # needs no boundary refinement, but is charged only for work it performed.
    refinement = 0
    for size in (.11, .055, .025):
        _, (order, axis, threshold, _) = best
        if not order:
            break
        a, b = tangent_frame(axis)
        settings = [(unit(axis+sign*size*direction), threshold) for sign in (-1, 1) for direction in (a, b)]
        settings.extend((axis, threshold+sign*size) for sign in (-1, 1))
        options = [fit_model(*base, branch, normal, cut) for normal, cut in settings for branch in (1, 2)]
        refinement += len(options)
        best = min([best, *options], key=lambda entry: entry[0])
    return best, 1 + len(directions)*len(THRESHOLDS)*4 + refinement


def rollout(initial, controls, transition):
    state = initial
    states = []
    for u in controls:
        state = transition(np.column_stack((state, np.full(len(state), u))))
        states.append(state)
    return np.stack(states)


def rmse(a, b):
    return float(np.square(a-b).mean()**.5)


def trial(family, order, seed, budget, source_axis):
    axis, threshold, teacher_weights = teacher_parameters(family, seed)
    rng = np.random.default_rng(seed+14001)
    train_data = rng.uniform(-.9, .9, (max(BUDGETS), 3))
    valid = rng.uniform(-.9, .9, (24, 3))
    test = rng.uniform(-.95, .95, (512, 3))
    initial = rng.uniform(-.66, .66, (72, 2))

    def truth(x):
        return features(x, order, axis, threshold) @ teacher_weights

    observed = truth(train_data) + rng.uniform(-.002, .002, (len(train_data), 2))
    train, labels = train_data[:budget], observed[:budget]
    expected = truth(valid) + rng.uniform(-.002, .002, (len(valid), 2))
    reference = [rollout(initial, controls, truth) for controls in SCHEDULES]
    aligned = neighbors(unit(CHART.T @ source_axis))
    scratch = list(DIRECTIONS)
    randomized = [unit(row) for row in rng.normal(size=(9, 3))]
    mixed = [aligned[i] for i in (4, 1, 3, 5, 7)] + [scratch[i] for i in (0, 1, 2, 6)]
    banks = {"transferred": aligned, "mixed": mixed, "scratch": scratch,
             "random": randomized, "unmapped": neighbors(source_axis)}
    output = {}
    for arm, directions in banks.items():
        started = perf_counter()
        (score, (chosen, fitted_axis, cut, weights)), fits = fit_bank(train, labels, valid, expected, directions)
        seconds = perf_counter()-started

        def fitted(x):
            return features(x, chosen, fitted_axis, cut) @ weights

        dot = float(fitted_axis @ axis) if chosen else 0.
        output[arm] = {"order": chosen, "fit_count": fits, "seconds": seconds, "validation_score": score,
                       "axis_alignment": abs(dot), "boundary_offset_error": abs(np.sign(dot)*cut-threshold) if chosen else None,
                       "one_step_rmse": rmse(fitted(test), truth(test)),
                       "rollout_rmse": [rmse(rollout(initial, controls, fitted), expected_path)
                                        for controls, expected_path in zip(SCHEDULES, reference, strict=True)]}
    return {"regime": family, "order": order, "seed": seed, "fit_samples": budget,
            "true_axis": axis.tolist(), "true_threshold": threshold, "arms": output}


def run(prior):
    torch.set_num_threads(2)
    source_axis, source = select_source(json.loads(prior))
    rows = []
    for family in REGIMES:
        for order in (1, 2):
            for seed in SEEDS:
                for budget in BUDGETS:
                    rows.append(trial(family, order, seed, budget, source_axis))
        print(family, len(rows), flush=True)
    return {"format": "visuaml-recurrent-boundary-transfer-v1", "source": source, "chart": CHART.tolist(),
            "validation_samples": 24, "rows": rows, "source_sha256": sha256(prior).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.source.read_bytes()), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
