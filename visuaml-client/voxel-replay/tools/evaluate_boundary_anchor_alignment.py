"""Learn a stored gate's destination direction from paired activation anchors."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

import evaluate_adaptive_boundary_transfer as adaptive
import evaluate_recurrent_boundary_transfer as fixed


CONDITIONS = ("broad", "thin", "shuffled", "unrelated")
SEEDS = (1013, 1031, 1061, 1091, 1129, 1163)
ANCHORS = (6, 24)
AUDIT_ANCHORS = 16
SOURCE_WIDTH = 12
CAPACITY = .12
MAX_RELATIVE_ERROR = .30


def orthogonal(size, rng):
    q, r = np.linalg.qr(rng.normal(size=(size, size)))
    return q * np.sign(np.diag(r))


def chart(source_gate, rng):
    rotation = orthogonal(3, rng)
    singular = rng.uniform(.55, 1.65, 3)
    transform = (rotation * singular) @ orthogonal(3, rng)
    placement = orthogonal(SOURCE_WIDTH, rng)
    observed_gate = placement[:, :3] @ source_gate
    offset = rng.uniform(-.3, .3, 3)
    return transform, placement, observed_gate, offset


def ambient_state(points, transform, placement, offset, rng):
    core = points @ transform.T + offset
    nuisance = rng.normal(0., .65, size=(len(points), SOURCE_WIDTH-3))
    return np.column_stack((core, nuisance)) @ placement.T + rng.normal(0., .02, (len(points), SOURCE_WIDTH))


def relative_error(predicted, expected):
    return fixed.rmse(predicted, expected) / max(1e-12, float(np.std(expected)))


def fit_anchor_gate(inputs, outputs, gate, checks, expected, on_support, support_expected):
    """Estimate the one task-relevant covector and independently audit it."""
    started = perf_counter()
    design = fixed.affine(inputs)
    scores = outputs @ gate
    local = np.linalg.lstsq(design, scores, rcond=None)[0]
    elapsed = perf_counter()-started
    ambient = np.linalg.lstsq(design, outputs, rcond=None)[0] @ gate
    if not np.allclose(ambient, local, atol=1e-11, rtol=1e-11):
        raise RuntimeError("Scalar gate solve and full linear chart pullback disagree.")
    audit_started = perf_counter()
    direction = local[1:]
    if np.linalg.norm(direction) < 1e-12:
        raise RuntimeError("Fixture has no identified direction.")
    singular = np.linalg.svd(inputs-inputs.mean(0), compute_uv=False)
    spread = float(singular[-1]/max(singular[0], 1e-12))
    check_error = relative_error(fixed.affine(checks) @ local, expected @ gate)
    admitted = spread >= CAPACITY and check_error <= MAX_RELATIVE_ERROR
    route_elapsed = elapsed + perf_counter()-audit_started
    on_support_error = relative_error(fixed.affine(on_support) @ local, support_expected @ gate)
    return fixed.unit(direction), {
        "singular_ratio": spread, "broad_error": check_error, "on_support_error": on_support_error,
        "calibration_error": relative_error(design @ local, scores), "admitted": bool(admitted),
        "scalar_solve_seconds": elapsed, "chart_decision_seconds": route_elapsed,
    }


def evaluate(seed, order, condition, anchors, source_gate):
    rng = np.random.default_rng(seed + 62001)
    transform, placement, gate, offset = chart(source_gate, rng)
    calibration = rng.normal(0., adaptive.SCALE, size=(max(ANCHORS), 3))
    broad = rng.normal(0., adaptive.SCALE, size=(AUDIT_ANCHORS, 3))
    support = rng.normal(0., adaptive.SCALE, size=(AUDIT_ANCHORS, 3))
    if condition == "thin":
        calibration[:, 2] = support[:, 2] = 0.
    source = ambient_state(calibration, transform, placement, offset, rng)
    audit = ambient_state(broad, transform, placement, offset, rng)
    support_source = ambient_state(support, transform, placement, offset, rng)
    if condition == "shuffled":
        source = np.roll(source[:anchors], 1, axis=0)
        audit = np.roll(audit, 2, axis=0)
        support_source = np.roll(support_source, 3, axis=0)

    direction, diagnostics = fit_anchor_gate(calibration[:anchors], source[:anchors], gate, broad, audit,
                                             support, support_source)
    oracle = fixed.unit(transform.T @ source_gate)
    true = fixed.unit(transform.T @ fixed.PARENT_GATE)
    if condition == "unrelated":
        true = fixed.tangent_frame(true)[seed % 2]
    threshold = rng.uniform(-.29, .29)
    weights = np.vstack((fixed.BASE + rng.normal(0., .012, fixed.BASE.shape), np.array([.38, -.24])))
    train = rng.normal(0., adaptive.SCALE, size=(24, 3))
    valid = rng.normal(0., adaptive.SCALE, size=(24, 3))
    test = rng.uniform(-.95, .95, (512, 3))
    initial = rng.uniform(-.66, .66, (64, 2))

    def truth(points):
        return fixed.features(points, order, true, threshold) @ weights

    labels = truth(train) + rng.uniform(-.002, .002, (len(train), 2))
    expected = truth(valid) + rng.uniform(-.002, .002, (len(valid), 2))
    routes = [fixed.rollout(initial, schedule, truth) for schedule in fixed.SCHEDULES]
    start = perf_counter()
    suggested, strength = adaptive.directional_moment(train, labels, np.eye(3))
    prior = adaptive.routing(suggested, strength, direction)
    spectral_seconds = perf_counter()-start
    banks = {"scratch": fixed.DIRECTIONS, "paired": fixed.neighbors(direction),
             "oracle_chart": fixed.neighbors(oracle), "spectral_only": fixed.neighbors(suggested)}
    results = {}
    for name, bank in banks.items():
        start = perf_counter()
        (_, (chosen, fitted_axis, cut, coefficients)), fits = fixed.fit_bank(train, labels, valid, expected, bank)
        elapsed = perf_counter()-start

        def fitted(points):
            return fixed.features(points, chosen, fitted_axis, cut) @ coefficients

        with np.errstate(over="ignore", invalid="ignore"):
            scores = [fixed.rmse(fixed.rollout(initial, controls, fitted), actual)
                      for controls, actual in zip(fixed.SCHEDULES, routes, strict=True)]
        extra = {"paired": diagnostics["scalar_solve_seconds"], "spectral_only": spectral_seconds}.get(name, 0.)
        results[name] = {"rollout_rmse": [value if isfinite(value) else None for value in scores],
                         "diverged_schedules": sum(not isfinite(value) for value in scores),
                         "one_step_rmse": fixed.rmse(fitted(test), truth(test)), "fit_count": fits,
                         "search_seconds": elapsed, "seconds": elapsed+extra, "order": chosen}
    for name, accepted in (("chart_guard", diagnostics["admitted"]),
                           ("joint_guard", diagnostics["admitted"] and prior["reuse"])):
        choice = "paired" if accepted else "scratch"
        spent = diagnostics["chart_decision_seconds"] + (spectral_seconds if name == "joint_guard" else 0.)
        results[name] = dict(results[choice], chosen=choice, seconds=results[choice]["search_seconds"]+spent)
    return {"condition": condition, "order": order, "seed": seed,
            "calibration_pairs": anchors, "held_out_pairs_per_audit": AUDIT_ANCHORS,
            "chart_alignment": float(abs(direction @ oracle)), "target_alignment": float(abs(direction @ true)),
            "chart": diagnostics, "target_gate": prior, "arms": results}


def run(prior):
    source_gate = np.asarray(json.loads(prior)["source"]["axis"])
    rows = []
    for condition in CONDITIONS:
        for order in (1, 2):
            for seed in SEEDS:
                for num in ANCHORS:
                    rows.append(evaluate(seed, order, condition, num, source_gate))
        print(condition, len(rows), flush=True)
    return {"format": "visuaml-boundary-anchor-alignment-v1", "source_width": SOURCE_WIDTH,
            "capacity_threshold": CAPACITY, "relative_error_threshold": MAX_RELATIVE_ERROR,
            "rows": rows, "source_sha256": sha256(prior).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.source.read_bytes()), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
