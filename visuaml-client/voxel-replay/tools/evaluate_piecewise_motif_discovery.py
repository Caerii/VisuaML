"""Discover a state-dependent transition and test its boundary independently."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


KINDS = ("affine", "quadratic", "smooth", "steep_smooth", "piecewise_affine", "piecewise_quadratic")
SEEDS = (17, 41, 73, 103, 149, 179, 211, 257)
BASE = np.array([[.06, -.02], [.44, .10], [-.12, .32], [.18, -.15]])
QUADRATIC = np.array([[.05, -.02], [-.02, .04], [.00, -.02], [-.03, .05], [.02, .01], [.03, .04]])
JUMP = np.array([.47, -.34])
INTERACTION = np.array([.19, .16])
SCALES = (.035, .070)
NOISE = .0015
THRESHOLDS = np.linspace(-.24, .24, 9)
IDENTITY = np.eye(3)
DIRECTIONS = tuple(IDENTITY) + tuple(
    (IDENTITY[i] + sign*IDENTITY[j]) / np.sqrt(2.)
    for i, j in combinations(range(3), 2) for sign in (-1, 1)
)
UPPER = np.triu_indices(3)


def affine(x):
    return np.column_stack((np.ones(len(x)), x))


def quadratic(x):
    return x[:, UPPER[0]] * x[:, UPPER[1]]


def positive(score, sharpness):
    if sharpness is None:
        return np.maximum(score, 0.)
    return np.logaddexp(0., sharpness * score) / sharpness


def features(x, order, axis=None, threshold=None, sharpness=None):
    terms = [affine(x)]
    if order == 2:
        terms.append(quadratic(x))
    if axis is not None:
        active = positive(x @ axis - threshold, sharpness)
        terms.append(active[:, None] if order == 1 else active[:, None] * affine(x))
    return np.column_stack(terms)


def true_transition(x, kind, axis, threshold):
    output = affine(x) @ BASE
    if kind in ("quadratic", "piecewise_quadratic"):
        output += quadratic(x) @ QUADRATIC
    if kind in ("affine", "quadratic"):
        return output
    sharpness = {"smooth": 5., "steep_smooth": 32.}.get(kind)
    active = positive(x @ axis - threshold, sharpness)
    output += active[:, None] * JUMP
    if kind == "piecewise_quadratic":
        output += (active * x[:, 1])[:, None] * INTERACTION
    return output


def dictionary():
    yield "global-affine", (1,)
    yield "global-quadratic", (2,)
    for axis in DIRECTIONS:
        for threshold in THRESHOLDS:
            for order in (1, 2):
                yield "piecewise", (order, axis, threshold, None)
                for sharpness in (4., 12., 30.):
                    yield "smooth", (order, axis, threshold, sharpness)


def rmse(predicted, observed):
    return float(np.sqrt(np.mean((predicted-observed)**2)))


def fit_models(train, labels, validation, truth):
    best = {}
    for family, config in dictionary():
        design = features(train, *config)
        weights = np.linalg.solve(design.T @ design + 1e-6*np.eye(design.shape[1]), design.T @ labels)
        error = rmse(features(validation, *config) @ weights, truth)
        score = error + NOISE * design.shape[1] / 12
        if family not in best or score < best[family][0]:
            best[family] = (score, error, config, weights)
    return best


def jump_probe(oracle, axis, threshold, rng):
    # Hold tangent coordinates fixed while approaching the proposed surface along its normal.
    tangents = rng.uniform(-.55, .55, size=(12, 3))
    centers = tangents + (threshold - tangents @ axis)[:, None] * axis
    middle = oracle(centers)
    jumps = [np.linalg.norm(oracle(centers + h*axis) + oracle(centers - h*axis) - 2*middle, axis=1)/h
             for h in SCALES]
    coarse = float(np.median(jumps[1]))
    fine = float(np.median(jumps[0]))
    return {"fine": fine, "coarse": coarse, "ratio": fine/max(coarse, 1e-12),
            "confirmed": fine >= .05 and fine >= .72*coarse}


def trial(kind, seed, shifted):
    rng = np.random.default_rng(seed)
    axis = DIRECTIONS[seed % len(DIRECTIONS)].copy()
    threshold = float(THRESHOLDS[seed % len(THRESHOLDS)])
    if shifted:
        axis += rng.normal(0., .16, size=3)
        axis /= np.linalg.norm(axis)
        threshold += .027

    def oracle(x):
        return true_transition(x, kind, axis, threshold)

    train = rng.uniform(-1., 1., size=(144, 3))
    validation = rng.uniform(-1., 1., size=(160, 3))
    observed = oracle(train) + rng.uniform(-NOISE, NOISE, size=(len(train), 2))
    valid_observed = oracle(validation) + rng.uniform(-NOISE, NOISE, size=(len(validation), 2))
    fits = fit_models(train, observed, validation, valid_observed)
    raw = min(fits, key=lambda key: fits[key][0])
    _, _, (_, candidate_axis, candidate_threshold, _), _ = fits["piecewise"]
    boundary = jump_probe(oracle, candidate_axis, candidate_threshold, rng)
    eligible = [family for family in fits if family != "piecewise" or boundary["confirmed"]]
    chosen = min(eligible, key=lambda key: fits[key][0])

    test = rng.uniform(-1.25, 1.25, size=(512, 3))
    test_center = test + (threshold - test @ axis)[:, None] * axis
    near_boundary = test_center + rng.uniform(-.09, .09, size=(len(test), 1)) * axis
    initial = rng.uniform(-.8, .8, size=(64, 2))
    inputs = rng.uniform(-1., 1., size=(14, len(initial), 1))

    def roll(evolve):
        state = initial
        path = []
        for value in inputs:
            state = evolve(np.column_stack((state, value)))
            path.append(state)
        return np.stack(path)

    teacher_path = roll(oracle)
    measurements = {}
    for family, (_, error, config, weights) in fits.items():
        def predict(x):
            return features(x, *config) @ weights

        measurements[family] = {"validation_rmse": error, "test_rmse": rmse(predict(test), oracle(test)),
                                "boundary_rmse": rmse(predict(near_boundary), oracle(near_boundary)),
                                "rollout_rmse": rmse(roll(predict), teacher_path)}
    return {"kind": kind, "seed": seed, "off_grid": shifted, "raw": raw, "chosen": chosen,
            "candidate_alignment": float(abs(candidate_axis @ axis)),
            "candidate_threshold": float(candidate_threshold), "true_threshold": threshold,
            "boundary": boundary, "fits": measurements}


def run():
    rows = [trial(family, seed, off_grid) for off_grid in (False, True)
            for family in KINDS for seed in SEEDS]
    return {"format": "visuaml-piecewise-discovery-v1", "numpy": np.__version__, "scales": SCALES,
            "noise": NOISE, "rows": rows, "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
