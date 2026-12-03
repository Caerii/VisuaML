"""Discover a state-dependent transition and test its boundary independently."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np


KINDS = ("affine", "quadratic", "smooth", "steep_smooth", "piecewise_affine", "piecewise_quadratic")
SEEDS = (17, 41, 73, 103, 149, 179, 211, 257)
REFINEMENT_SEEDS = (277, 311, 347, 379, 409, 443, 479, 523)
COST_CONTROL_SEEDS = (547, 587, 619, 653, 691, 727, 751, 787)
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


def fit(train, labels, validation, truth, config):
    design = features(train, *config)
    weights = np.linalg.solve(design.T @ design + 1e-6*np.eye(design.shape[1]), design.T @ labels)
    error = rmse(features(validation, *config) @ weights, truth)
    return error + NOISE * design.shape[1] / 12, error, config, weights


def fit_models(train, labels, validation, truth):
    best = {}
    for family, config in dictionary():
        trial = fit(train, labels, validation, truth, config)
        if family not in best or trial[0] < best[family][0]:
            best[family] = trial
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


def refine_plane(oracle, axis, threshold, rng):
    tangent = rng.uniform(-.55, .55, size=(12, 3))
    centers = tangent + (threshold - tangent @ axis)[:, None] * axis
    offsets = np.linspace(-.30, .30, 21)
    line = centers[:, None, :] + offsets[None, :, None]*axis
    values = oracle(line.reshape(-1, 3)).reshape(*line.shape[:2], 2)
    second = np.linalg.norm(values[:, :-2] + values[:, 2:] - 2*values[:, 1:-1], axis=-1)
    peaks = []
    for center, response in zip(centers, second, strict=True):
        strongest = int(response.argmax())
        if strongest in (0, len(response)-1) or response[strongest] < .0015:
            continue
        neighbor = strongest - 1 if response[strongest-1] >= response[strongest+1] else strongest + 1
        rank = [strongest, neighbor]
        estimated = np.average(offsets[np.array(rank)+1], weights=response[rank])
        peaks.append(center + estimated * axis)
    if len(peaks) < 6:
        return None, len(line)*len(offsets)
    points = np.array(peaks)
    center = points.mean(0)
    _, _, right = np.linalg.svd(points - center)
    normal = right[-1]
    if normal @ axis < 0:
        normal = -normal
    return (normal, float(normal @ center), len(peaks)), len(line)*len(offsets)


def fit_random_refinement(oracle, data, initial, budget, rng):
    """Use the same oracle allowance for random samples and continuous fit refinement."""
    train, labels, validation, valid_observed = data
    # Reserve exactly the same number of evaluations as the targeted arm for confirmation.
    random = rng.uniform(-1., 1., size=(budget - 60, 3))
    inputs = np.concatenate((train, random))
    values = np.concatenate((labels, oracle(random)))

    def score(config):
        return fit(inputs, values, validation, valid_observed, config)

    best = score(initial)
    for step in (.24, .12, .06, .03, .015, .0075):
        for _ in range(3):
            _, _, (order, axis, threshold, _), _ = best
            configs = [(3-order, axis, threshold, None)]
            for index in range(4):
                for sign in (-1, 1):
                    if index == 3:
                        configs.append((order, axis, threshold+sign*step, None))
                    else:
                        shifted = axis + sign*step*IDENTITY[index]
                        configs.append((order, shifted/np.linalg.norm(shifted), threshold, None))
            best = min((best, *(score(config) for config in configs)), key=lambda row: row[0])
    return best


def trial(kind, seed, shifted, refine=False, budget_control=False):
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

    refined = None
    random_control = None
    if refine:
        local_rng = np.random.default_rng(seed + 20000)
        started = perf_counter()
        # An affine or quadratic model needs no additional boundary probe.
        proposal, samples = (None, 0) if raw.startswith("global") else refine_plane(
            oracle, candidate_axis, candidate_threshold, local_rng,
        )
        decision = chosen
        refined_boundary = None
        if proposal is not None:
            normal, intercept, peaks = proposal
            refined_boundary = jump_probe(oracle, normal, intercept, local_rng)
            refined_boundary.update(peaks=peaks, axis_alignment=float(abs(normal @ axis)), threshold=intercept)
            fits["refined-piecewise"] = min((fit(train, observed, validation, valid_observed,
                                                 (order, normal, intercept, None)) for order in (1, 2)),
                                            key=lambda model: model[0])
            if refined_boundary["confirmed"] and fits["refined-piecewise"][0] < fits[chosen][0]:
                decision = "refined-piecewise"
        refined = {"boundary": refined_boundary, "chosen": decision, "scan_samples": samples,
                   "confirmation_samples": 60 if proposal is not None else 0,
                   "seconds": perf_counter() - started}
        if budget_control and samples:
            control_rng = np.random.default_rng(seed + 40000)
            budget = refined["scan_samples"] + refined["confirmation_samples"]
            started = perf_counter()
            fits["random-piecewise"] = fit_random_refinement(
                oracle, (train, observed, validation, valid_observed), fits["piecewise"][2], budget, control_rng,
            )
            _, _, (_, normal, intercept, _), _ = fits["random-piecewise"]
            control_probe = jump_probe(oracle, normal, intercept, control_rng)
            control_choice = chosen
            if control_probe["confirmed"] and fits["random-piecewise"][0] < fits[chosen][0]:
                control_choice = "random-piecewise"
            random_control = {"boundary": control_probe, "chosen": control_choice, "samples": budget,
                              "seconds": perf_counter() - started}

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

        measurements[family] = {"order": config[0], "validation_rmse": error,
                                "test_rmse": rmse(predict(test), oracle(test)),
                                "boundary_rmse": rmse(predict(near_boundary), oracle(near_boundary)),
                                "rollout_rmse": rmse(roll(predict), teacher_path)}
    return {"kind": kind, "seed": seed, "off_grid": shifted, "raw": raw, "chosen": chosen, "refined": refined,
            "random_control": random_control,
            "candidate_alignment": float(abs(candidate_axis @ axis)),
            "candidate_threshold": float(candidate_threshold), "true_threshold": threshold,
            "boundary": boundary, "fits": measurements}


def boundary_order_controls():
    """Separate first- from second-derivative jumps on a known scalar surface."""
    functions = {
        "affine_hinge": lambda x: positive(x, None),
        "quadratic_hinge": lambda x: positive(x, None)**2,
        "cubic_hinge": lambda x: positive(x, None)**3,
        "global_quadratic": lambda x: x**2,
        "global_cubic": lambda x: x**3,
        "steep_smooth_hinge": lambda x: positive(x, 32.),
        "very_steep_smooth_hinge": lambda x: positive(x, 256.),
    }
    rows = []
    for kind, f in functions.items():
        for offset in (0., .045):
            for h in (.035, .070, .140):
                a, b, c, d, e = (float(f(offset + i*h)) for i in (-2, -1, 0, 1, 2))
                rows.append({"kind": kind, "offset": offset, "step": h,
                             "first_derivative_jump_probe": (b+d-2*c)/h,
                             "second_derivative_jump_probe": (e-2*d-a+2*b)/h**2})
    return rows


def run():
    rows = [trial(family, seed, off_grid) for off_grid in (False, True)
            for family in KINDS for seed in SEEDS]
    fresh = [trial(family, seed, True, refine=True) for family in KINDS for seed in REFINEMENT_SEEDS]
    matched = [trial(family, seed, True, refine=True, budget_control=True)
               for family in KINDS for seed in COST_CONTROL_SEEDS]
    return {"format": "visuaml-piecewise-discovery-v1", "numpy": np.__version__, "scales": SCALES,
            "noise": NOISE, "rows": rows, "fresh_refinement": fresh,
            "equal_query_budget": matched,
            "known_boundary_order_controls": boundary_order_controls(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
