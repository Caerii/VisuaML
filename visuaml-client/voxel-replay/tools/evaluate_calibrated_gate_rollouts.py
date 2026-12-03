"""Calibrate accepted gate decisions over entire closed-loop trajectories."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import evaluate_nonlinear_boundary_alignment as alignment
import evaluate_recurrent_boundary_transfer as fixed
from visuaml.fast_weights.gate_calibration import conformal_gate_cutoff, wrong_branch_margin
from visuaml.fast_weights import gate_calibration


FAMILIES = ("affine", "quadratic", "cubic", "unrelated")
SEEDS = (2011, 2043, 2081, 2113, 2143, 2183, 2221, 2267)
BUDGETS = (32, 128)
HORIZON = 8
EPISODES = 256
REPETITIONS = 5


def signed_fit(raw, labels):
    best = None
    for sign in (-1, 1):
        scores = sign*raw
        ordered = np.unique(scores)
        cuts = np.concatenate(([ordered[0]-1e-9], (ordered[:-1]+ordered[1:])/2, [ordered[-1]+1e-9]))
        for threshold in cuts:
            margin = scores-threshold
            error = int(np.count_nonzero((margin > 0) != labels))
            candidate = (error, -float(np.min(abs(margin))), sign, float(threshold))
            if best is None or candidate < best:
                best = candidate
    return best[2:]


def predictor(family, seed, source):
    fixture = alignment.fixture(family, seed, source)
    rng, _, target, threshold, weights, anchors, scores, audit, audited, *_ = fixture
    linear, check_linear = alignment.chart_candidate(anchors, scores, audit, audited, False)
    curved, check_curved = alignment.chart_candidate(anchors, scores, audit, audited, True)
    quadratic = check_curved["audit_relative_error"] < .75*check_linear["audit_relative_error"]
    coefficients = curved if quadratic else linear

    def raw(points):
        return alignment.lift(points, quadratic) @ coefficients

    labeled = rng.uniform(-.83, .83, (48, 3))
    sign, cut = signed_fit(raw(labeled), target(labeled) > threshold)
    return (lambda points: sign*raw(points)-cut), target, threshold, weights, quadratic


def episodes(rng, count, condition):
    state = rng.uniform(-.67, .67, (count, 2))
    controls = rng.uniform(-.72, .72, (count, HORIZON))
    revision = np.zeros(HORIZON)
    if condition == "shifted":
        state[:, 0] += .45
        controls += .7
    if condition == "revision":
        revision[HORIZON//2:] = .28
    return state, controls, revision


def step(points, true_score, selected, weights, order):
    effect = np.where(selected, true_score**order, 0.)
    return np.clip(fixed.affine(points) @ weights + effect[:, None]*np.array([.36, -.25]), -1.35, 1.35)


def reference(episode, approximate, target, threshold, weights, order):
    state, controls, revisions = episode
    margins, predicted = [], []
    for i in range(HORIZON):
        points = np.column_stack((state, controls[:, i]))
        actual = target(points)-threshold-revisions[i]
        margins.append(actual)
        predicted.append(approximate(points))
        state = step(points, actual, actual > 0, weights, order)
    return np.stack(margins, 1), np.stack(predicted, 1), state


def score_policies(calibrated, rng):
    actual, predicted, _ = calibrated
    point_slot = rng.integers(HORIZON, size=len(actual))
    residual = abs(actual-predicted)
    return {"fixed_margin": .07,
            "point_residual": conformal_gate_cutoff(residual[np.arange(len(actual)), point_slot]),
            "episode_residual": conformal_gate_cutoff(residual.max(1)),
            "episode_wrong_margin": conformal_gate_cutoff(wrong_branch_margin(predicted, actual > 0).max(1))}


def selective_rollout(episode, expected, threshold_value, approximate, target, threshold, weights, order):
    state, controls, revisions = episode
    approx_count = wrong_count = 0
    first_error = np.full(len(state), HORIZON)
    actual_reference, predicted_reference, final_reference = expected
    for i in range(HORIZON):
        points = np.column_stack((state, controls[:, i]))
        actual = target(points)-threshold-revisions[i]
        estimate = approximate(points)
        use = abs(estimate) > threshold_value
        wrong = use & ((estimate > 0) != (actual > 0))
        first_error = np.where(wrong & (first_error == HORIZON), i, first_error)
        approx_count += int(use.sum())
        wrong_count += int(wrong.sum())
        state = step(points, actual, np.where(use, estimate > 0, actual > 0), weights, order)
    reference_errors = (abs(predicted_reference) > threshold_value) & ((predicted_reference > 0) != (actual_reference > 0))
    reference_first = np.min(np.where(reference_errors, np.arange(HORIZON), HORIZON), axis=1)
    if not np.array_equal(reference_first, first_error):
        raise RuntimeError("First branch error disagrees with reference-state scoring.")
    correct = first_error == HORIZON
    if not np.array_equal(state[correct], final_reference[correct]):
        raise RuntimeError("A branch-perfect trajectory changed state.")
    return {"episodes": len(state), "steps": state.shape[0]*HORIZON, "accepted": approx_count,
            "wrong_accepted": wrong_count, "episodes_with_error": int((~correct).sum()),
            "final_rmse": fixed.rmse(state, final_reference)}


def trial(family, seed, order, source):
    approximate, target, threshold, weights, quadratic = predictor(family, seed, source)
    model = (approximate, target, threshold, weights, order)
    rng = np.random.default_rng(seed+19001)
    rows = []
    for repetition in range(REPETITIONS):
        testing = {name: episodes(rng, EPISODES, name) for name in ("ordinary", "shifted", "revision")}
        testing_reference = {name: reference(values, *model) for name, values in testing.items()}
        for budget in BUDGETS:
            ordinary = reference(episodes(rng, budget, "ordinary"), *model)
            revision = reference(episodes(rng, budget, "revision"), *model)
            old_policy = score_policies(ordinary, rng)
            new_policy = score_policies(revision, rng)
            for name in ("ordinary", "shifted", "revision", "recalibrated_revision"):
                evaluation = "revision" if name == "recalibrated_revision" else name
                policy = new_policy if name == "recalibrated_revision" else old_policy
                arms = {}
                for key, value in policy.items():
                    result = selective_rollout(testing[evaluation], testing_reference[evaluation], value, *model)
                    arms[key] = {**result, "margin": value if np.isfinite(value) else None}
                rows.append({"family": family, "seed": seed, "order": order, "quadratic_chart": quadratic,
                             "repetition": repetition, "calibration_episodes": budget, "condition": name, "arms": arms})
    return rows


def run(prior):
    source = np.asarray(json.loads(prior)["source"]["axis"])
    rows = []
    for family in FAMILIES:
        for seed in SEEDS:
            for order in (1, 2):
                rows.extend(trial(family, seed, order, source))
        print(family, len(rows), flush=True)
    return {"format": "visuaml-calibrated-gate-rollouts-v1", "error_budget": .10, "horizon": HORIZON,
            "rows": rows, "source_sha256": sha256(prior).hexdigest(),
            "chart_runner_sha256": sha256(Path(alignment.__file__).read_bytes()).hexdigest(),
            "calibration_module_sha256": sha256(Path(gate_calibration.__file__).read_bytes()).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.source.read_bytes()), allow_nan=False)+"\n",
                           encoding="utf-8", newline="\n")
