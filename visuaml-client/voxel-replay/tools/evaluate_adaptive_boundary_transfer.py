"""Prospectively decide whether to spend a boundary search on a stored direction."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import evaluate_recurrent_boundary_transfer as fixed


SEEDS = (401, 449, 479, 509, 557, 593, 631, 673)
SCALE = .58
WARP = np.array([[1., .72, .21], [0., .58, -.16], [0., 0., .83]])
ALIGNMENT = .76
SPECTRAL_SHARE = .58


def directional_moment(points, values, warp):
    """Estimate the input direction of a vector-valued single-index residual."""
    standard = np.linalg.solve(warp.T, (points/SCALE).T).T
    linear = fixed.affine(points)
    residual = values - linear @ np.linalg.lstsq(linear, values, rcond=None)[0]
    scores = standard[:, :, None]*standard[:, None, :] - np.eye(standard.shape[1])
    moments = np.einsum("ni,njk->ijk", residual, scores) / len(points)
    gram = np.einsum("ijk,ilk->jl", moments, moments)
    eigenvalues, vectors = np.linalg.eigh(gram)
    direction = fixed.unit(np.linalg.solve(warp, vectors[:, -1]))
    concentration = float(max(eigenvalues[-1], 0.) / max(1e-20, eigenvalues.sum()))
    return direction, concentration


def routing(suggested, strength, source):
    alignment = float(abs(source @ suggested))
    accepted = strength >= SPECTRAL_SHARE and alignment >= ALIGNMENT
    return {"alignment": alignment, "concentration": strength, "reuse": bool(accepted)}


def trial(family, order, seed, budget, source, distribution):
    axis, threshold, weights = fixed.teacher_parameters(family, seed)
    rng = np.random.default_rng(seed+29001)
    warp = WARP if distribution == "correlated" else np.eye(3)
    train_all = SCALE * rng.normal(size=(max(fixed.BUDGETS), 3)) @ warp
    validation = SCALE * rng.normal(size=(24, 3)) @ warp
    test = rng.uniform(-.95, .95, (512, 3))
    initial = rng.uniform(-.66, .66, (72, 2))

    def truth(points):
        return fixed.features(points, order, axis, threshold) @ weights

    observed = truth(train_all) + rng.uniform(-.002, .002, (len(train_all), 2))
    train, labels = train_all[:budget], observed[:budget]
    expected = truth(validation) + rng.uniform(-.002, .002, (len(validation), 2))
    reference = [fixed.rollout(initial, controls, truth) for controls in fixed.SCHEDULES]

    started = perf_counter()
    suggested, strength = directional_moment(train, labels, warp)
    routed = routing(suggested, strength, source)
    moment_seconds = perf_counter()-started
    scratch = list(fixed.DIRECTIONS)
    transferred = fixed.neighbors(source)
    mixed = [transferred[i] for i in (4, 1, 3, 5, 7)] + [scratch[i] for i in (0, 1, 2, 6)]
    banks = {"scratch": scratch, "transferred": transferred, "mixed": mixed,
             "spectral_only": fixed.neighbors(suggested)}
    # The router chooses one existing bank. Reuse its offline benchmark result
    # and charge just that search and the routing calculation in its ledger.
    arms = {}
    for arm, directions in banks.items():
        started = perf_counter()
        (_, (chosen, fitted_axis, cut, parameters)), fits = fixed.fit_bank(train, labels, validation, expected, directions)
        elapsed = perf_counter()-started + (moment_seconds if arm == "spectral_only" else 0.)

        def fitted(points):
            return fixed.features(points, chosen, fitted_axis, cut) @ parameters

        arms[arm] = {"order": chosen, "fit_count": fits, "seconds": elapsed,
                     "one_step_rmse": fixed.rmse(fitted(test), truth(test)),
                     "rollout_rmse": [fixed.rmse(fixed.rollout(initial, controls, fitted), target)
                                      for controls, target in zip(fixed.SCHEDULES, reference, strict=True)]}
    choice = "transferred" if routed["reuse"] else "scratch"
    arms["routed"] = {**arms[choice], "seconds": arms[choice]["seconds"] + moment_seconds, "chosen": choice}
    uncorrected = None
    if distribution == "correlated":
        started = perf_counter()
        raw_direction, raw_strength = directional_moment(train, labels, np.eye(3))
        uncorrected = routing(raw_direction, raw_strength, source)
        raw_seconds = perf_counter()-started
        choice = "transferred" if uncorrected["reuse"] else "scratch"
        arms["uncorrected"] = {**arms[choice], "seconds": arms[choice]["seconds"] + raw_seconds, "chosen": choice}
    return {"regime": family, "order": order, "seed": seed, "fit_samples": budget, "distribution": distribution,
            "router": routed, "uncorrected_router": uncorrected,
            "estimated_axis_alignment": float(abs(suggested @ axis)), "decision_seconds": moment_seconds, "arms": arms}


def run(prior):
    receipt = json.loads(prior)
    source = fixed.unit(fixed.CHART.T @ np.asarray(receipt["source"]["axis"]))
    rows = []
    for distribution in ("iid", "correlated"):
        for family in fixed.REGIMES:
            for order in (1, 2):
                for seed in SEEDS:
                    for budget in fixed.BUDGETS:
                        rows.append(trial(family, order, seed, budget, source, distribution))
            print(distribution, family, len(rows), flush=True)
    return {"format": "visuaml-adaptive-boundary-transfer-v1", "alignment_threshold": ALIGNMENT,
            "concentration_threshold": SPECTRAL_SHARE, "source_sha256": sha256(prior).hexdigest(),
            "fixed_runner_sha256": sha256(Path(fixed.__file__).read_bytes()).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.source.read_bytes()), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
