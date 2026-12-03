"""Try repairing a gate's offset before fresh episode calibration after a known revision."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import evaluate_calibrated_gate_rollouts as gates
import evaluate_recurrent_boundary_transfer as fixed
from visuaml.fast_weights.gate_calibration import conformal_gate_cutoff, wrong_branch_margin
from visuaml.fast_weights import gate_calibration


SEEDS = (2309, 2347, 2381, 2417, 2473, 2503, 2539, 2591)
LABELS = 8
CAL = 32
START = gates.HORIZON//2


def threshold_from_labels(scores, labels):
    ordered = np.unique(scores)
    cuts = np.concatenate(([ordered[0]-1e-9], (ordered[:-1]+ordered[1:])/2, [ordered[-1]+1e-9, 0.]))
    return min(cuts, key=lambda threshold: (int(np.count_nonzero((scores > threshold) != labels)),
                                             abs(threshold), threshold))


def active_indices(scores, oracle):
    """Probe near a tentative transition using only previously acquired labels."""
    ordered = np.argsort(scores)
    lo, hi = -1, len(ordered)
    chosen, labels = [], []
    remaining = set(range(len(ordered)))
    for _ in range(LABELS):
        mid = (lo+hi)//2
        if mid not in remaining:
            mid = min(remaining, key=lambda i: (abs(i-mid), i))
        idx = int(ordered[mid])
        label = bool(oracle(idx))
        chosen.append(idx)
        labels.append(label)
        remaining.remove(mid)
        if label:
            hi = min(hi, mid)
        else:
            lo = max(lo, mid)
    return chosen, labels


def trajectory(episode, model, change, offset, cut=None, expected=None):
    estimate, target, threshold, weights, order = model
    state, controls, _ = episode
    trace = []
    accepted = incorrect = 0
    first_error = np.full(len(state), gates.HORIZON)
    for time in range(gates.HORIZON):
        points = np.column_stack((state, controls[:, time]))
        revised = time >= START
        score = target(points)-threshold+ (change(points) if revised else 0.)
        guessed = estimate(points) - (offset if revised else 0.)
        truth = score > 0
        wrong_margin = wrong_branch_margin(guessed, truth)
        trace.append(wrong_margin)
        if cut is None:
            choice = truth
        else:
            yes = abs(guessed) > cut
            wrong = yes & (truth != (guessed > 0))
            first_error = np.where(wrong & (first_error == gates.HORIZON), time, first_error)
            accepted += int(yes.sum())
            incorrect += int(wrong.sum())
            choice = np.where(yes, guessed > 0, truth)
        state = gates.step(points, score, choice, weights, order)
    if cut is None:
        return np.stack(trace, 1), state
    before = np.min(np.where(expected[0] > cut, np.arange(gates.HORIZON), gates.HORIZON), axis=1)
    if not np.array_equal(first_error, before) or not np.array_equal(state[before == gates.HORIZON],
                                                                     expected[1][before == gates.HORIZON]):
        raise RuntimeError("Reference-scored error and closed-loop behavior disagree.")
    return {"accepted": accepted, "wrong_accepted": incorrect,
            "episodes_with_error": int((first_error < gates.HORIZON).sum()),
            "final_rmse": fixed.rmse(state, expected[1])}


def trial(family, condition, seed, order, source):
    estimate, target, threshold, weights, _ = gates.predictor(family, seed, source)
    model = (estimate, target, threshold, weights, order)
    rng = np.random.default_rng(seed+34507)
    magnitude = rng.uniform(.18, .38)

    def change(points):
        return -.12 + .45*points[:, 1] if condition == "shape" else -magnitude

    rows = []
    for repetition in range(5):
        pool = rng.uniform(-.8, .8, (96, 3))
        pred = estimate(pool)

        def oracle(index):
            point = pool[index:index+1]
            return bool((target(point)-threshold+change(point))[0] > 0)

        active, active_labels = active_indices(pred, oracle)
        passive = rng.choice(len(pool), LABELS, replace=False)
        passive_labels = [oracle(i) for i in passive]
        offsets = {"recalibrate_only": 0.,
                   "passive_offset": float(threshold_from_labels(pred[passive], np.asarray(passive_labels))),
                   "active_offset": float(threshold_from_labels(pred[active], np.asarray(active_labels)))}
        calibration = gates.episodes(rng, CAL+1, "ordinary")
        evaluation = gates.episodes(rng, gates.EPISODES, "ordinary")
        results = {}
        for arm, offset in offsets.items():
            count = CAL+1 if arm == "recalibrate_only" else CAL
            seeds = (calibration[0][:count], calibration[1][:count], calibration[2])
            calibration_scores, _ = trajectory(seeds, model, change, offset)
            cut = conformal_gate_cutoff(calibration_scores.max(1))
            reference = trajectory(evaluation, model, change, offset)
            measured = trajectory(evaluation, model, change, offset, cut, reference)
            results[arm] = {**measured, "offset": offset, "margin": cut, "calibration_episodes": count,
                            "target_labels": count*gates.HORIZON + (0 if arm == "recalibrate_only" else LABELS)}
        rows.append({"family": family, "condition": condition, "seed": seed, "order": order,
                     "repetition": repetition, "episodes": gates.EPISODES, "steps": gates.EPISODES*gates.HORIZON,
                     "arms": results})
    return rows


def run(prior):
    source = np.asarray(json.loads(prior)["source"]["axis"])
    rows = []
    for condition in ("offset", "shape"):
        for family in ("affine", "quadratic", "cubic"):
            for seed in SEEDS:
                for order in (1, 2):
                    rows.extend(trial(family, condition, seed, order, source))
            print(condition, family, len(rows), flush=True)
    return {"format": "visuaml-gate-revision-repair-v1", "rows": rows,
            "source_sha256": sha256(prior).hexdigest(),
            "calibration_runner_sha256": sha256(Path(gates.__file__).read_bytes()).hexdigest(),
            "calibration_module_sha256": sha256(Path(gate_calibration.__file__).read_bytes()).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.source.read_bytes()), allow_nan=False)+"\n",
                           encoding="utf-8", newline="\n")
