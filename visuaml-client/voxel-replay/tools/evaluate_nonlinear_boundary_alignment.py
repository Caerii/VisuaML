"""Transfer a source score through hidden curved charts and verify its regime."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

import evaluate_boundary_anchor_alignment as anchor
import evaluate_recurrent_boundary_transfer as fixed


FAMILIES = ("affine", "quadratic", "thin_quadratic", "cubic", "unrelated")
SEEDS = (1511, 1553, 1597, 1619, 1669, 1709, 1741, 1783)
BUDGETS = (12, 32)
AUDIT = 24
LIFT = np.triu_indices(3)
ERROR_LIMIT = .20
SPREAD_LIMIT = .045


def lift(points, quadratic):
    raw = fixed.affine(points)
    if not quadratic:
        return raw
    return np.column_stack((raw, points[:, LIFT[0]] * points[:, LIFT[1]]))


def chart_candidate(points, paired_scores, audit_points, audit_scores, quadratic):
    start = perf_counter()
    design = lift(points, quadratic)
    singular = np.linalg.svd(design[:, 1:]-design[:, 1:].mean(0), compute_uv=False)
    spread = float(singular[-1]/max(singular[0], 1e-12))
    weight = np.linalg.lstsq(design, paired_scores, rcond=1e-8)[0]
    error = anchor.relative_error(lift(audit_points, quadratic) @ weight, audit_scores)
    return weight, {"audit_relative_error": error, "lifted_singular_ratio": spread,
                    "admitted": bool(spread >= SPREAD_LIMIT and error <= ERROR_LIMIT),
                    "seconds": perf_counter()-start}


def calibrated_score(points, quadratic, weight, center, scale):
    return (lift(points, quadratic) @ weight-center) / scale


def response_features(points, score, sign, threshold, order):
    return np.column_stack((fixed.affine(points), np.maximum(sign*score-threshold, 0.)**order))


def fit_receiver(train, labels, valid, val_labels, scoring):
    """Refit threshold, hinge order and output coefficients on receiver labels."""
    start = perf_counter()
    train_score, val_score = scoring(train), scoring(valid)
    best = None
    fits = 0

    def fit(sign, threshold, order):
        nonlocal fits
        fits += 1
        design = response_features(train, train_score, sign, threshold, order)
        gram = design.T @ design
        weight = np.linalg.solve(gram+1e-7*np.eye(len(gram)), design.T @ labels)
        val = response_features(valid, val_score, sign, threshold, order) @ weight
        error = fixed.rmse(val, val_labels)
        return error, (sign, threshold, order, weight)

    for sign in (-1, 1):
        for threshold in np.linspace(-1.25, 1.25, 17):
            for order in (1, 2):
                candidate = fit(sign, threshold, order)
                if best is None or candidate[0] < best[0]:
                    best = candidate
    for size in (.07, .035, .0175):
        _, (sign, threshold, order, _) = best
        best = min((best, fit(sign, threshold-size, order), fit(sign, threshold+size, order)), key=lambda row: row[0])
    error, (sign, threshold, order, weight) = best
    elapsed = perf_counter()-start

    def predict(points):
        return response_features(points, scoring(points), sign, threshold, order) @ weight

    def boundary(points):
        return sign*scoring(points) > threshold

    return predict, boundary, {"validation_rmse": error, "order": order, "fits": fits, "seconds": elapsed}


def fixture(family, seed, source_normal):
    rng = np.random.default_rng(seed+16009)
    mapping = anchor.orthogonal(3, rng)
    normal = mapping.T @ source_normal
    t1, t2 = fixed.tangent_frame(normal)
    shear = 0. if family == "affine" else rng.uniform(1.05, 1.6)
    placement = anchor.orthogonal(anchor.SOURCE_WIDTH, rng)
    source_gate = placement[:, :3] @ source_normal
    offset = rng.uniform(-.23, .23, 3)

    def transported(points):
        left, right = points @ t1, points @ t2
        curve = left*right**2 if family == "cubic" else left*right
        return points + shear*curve[:, None]*normal

    def noiseless_chart(points):
        return transported(points) @ normal

    def source_score(points):
        source = anchor.ambient_state(transported(points), mapping, placement, offset, rng)
        return source @ source_gate

    def make_anchors(count):
        if family == "thin_quadratic":
            axes = np.stack((t1, t2, normal))
            return rng.uniform(-.9, .9, (count, 1))*axes[np.arange(count) % 3]
        return rng.uniform(-.85, .85, (count, 3))

    calibration = make_anchors(max(BUDGETS))
    scores = source_score(calibration)
    audit = rng.uniform(-.9, .9, (AUDIT, 3))
    audited_scores = source_score(audit)
    support = make_anchors(AUDIT)
    support_scores = source_score(support)
    target = (lambda points: points @ t1) if family == "unrelated" else noiseless_chart
    threshold = rng.uniform(-.31, .31)
    weights = fixed.BASE + rng.normal(0., .017, fixed.BASE.shape)
    return rng, noiseless_chart, target, threshold, weights, calibration, scores, audit, audited_scores, support, support_scores


def trial(family, order, seed, source_normal):
    rng, oracle, target, threshold, weights, points, scores, audit, audits, support, supports = fixture(family, seed, source_normal)
    train = rng.uniform(-.85, .85, (28, 3))
    valid = rng.uniform(-.85, .85, (28, 3))
    test = rng.uniform(-1., 1., (1024, 3))
    initial = rng.uniform(-.66, .66, (64, 2))

    def truth(rows):
        return fixed.affine(rows) @ weights + np.maximum(target(rows)-threshold, 0.)[:, None]**order * np.array([.38, -.26])

    labels = truth(train) + rng.uniform(-.002, .002, (len(train), 2))
    valid_labels = truth(valid) + rng.uniform(-.002, .002, (len(valid), 2))
    expected = truth(test)
    true_gate = target(test) > threshold
    near = np.abs(target(test)-threshold) < .075
    paths = [fixed.rollout(initial, inputs, truth) for inputs in fixed.SCHEDULES]

    def metrics(predict, boundary):
        with np.errstate(over="ignore", invalid="ignore"):
            errors = [fixed.rmse(fixed.rollout(initial, controls, predict), actual)
                      for controls, actual in zip(fixed.SCHEDULES, paths, strict=True)]
        guessed = boundary(test)
        return {"one_step_rmse": fixed.rmse(predict(test), expected),
                "rollout_rmse": [x if isfinite(x) else None for x in errors],
                "boundary_disagreement": float(np.mean(guessed != true_gate)),
                "near_boundary_disagreement": float(np.mean(guessed[near] != true_gate[near])) if near.any() else None,
                "near_boundary_points": int(near.sum())}

    start = perf_counter()
    (validation, (chosen, normal, cut, coefficients)), count = fixed.fit_bank(train, labels, valid, valid_labels, fixed.DIRECTIONS)
    search_seconds = perf_counter()-start
    scratch = {**metrics(lambda x: fixed.features(x, chosen, normal, cut) @ coefficients,
                         lambda x: x @ normal > cut if chosen else np.zeros(len(x), dtype=bool)),
               "validation_rmse": validation-.0005*bool(chosen), "order": chosen, "fits": count, "seconds": search_seconds}
    prior = fit_receiver(train, labels, valid, valid_labels, lambda x: oracle(x)/.55)
    oracle_result = {**metrics(*prior[:2]), **prior[2]}
    output = []
    for count in BUDGETS:
        center, scale = float(scores[:count].mean()), max(1e-12, float(scores[:count].std()))
        arms = {"scratch": scratch, "oracle_chart": oracle_result}
        charts = {}
        for name, quadratic in (("affine", False), ("quadratic", True)):
            weight, diagnostics = chart_candidate(points[:count], scores[:count], audit, audits, quadratic)
            diagnostics["on_support_relative_error"] = anchor.relative_error(lift(support, quadratic) @ weight, supports)
            charts[name] = diagnostics
            predict, boundary, fit = fit_receiver(train, labels, valid, valid_labels,
                                                  lambda x: calibrated_score(x, quadratic, weight, center, scale))
            arms[name] = {**metrics(predict, boundary), **fit}

        linear, curved = charts["affine"], charts["quadratic"]
        if curved["admitted"] and curved["audit_relative_error"] < .75*linear["audit_relative_error"]:
            chart = "quadratic"
        elif linear["admitted"]:
            chart = "affine"
        else:
            chart = "scratch"
        route = chart if arms[chart]["validation_rmse"] <= scratch["validation_rmse"] else "scratch"
        chart_cost = linear["seconds"] + curved["seconds"]
        joint_cost = chart_cost + scratch["seconds"] + (arms[chart]["seconds"] if chart != "scratch" else 0.)
        arms["chart_guard"] = dict(arms[chart], chosen=chart, seconds=chart_cost+arms[chart]["seconds"])
        arms["joint_guard"] = dict(arms[route], chosen=route, seconds=joint_cost)
        output.append({"family": family, "order": order, "seed": seed, "pairs": count,
                       "charts": charts, "arms": arms})
    return output


def run(prior):
    source_normal = np.asarray(json.loads(prior)["source"]["axis"])
    rows = []
    for family in FAMILIES:
        for seed in SEEDS:
            for order in (1, 2):
                rows.extend(trial(family, order, seed, source_normal))
        print(family, len(rows), flush=True)
    return {"format": "visuaml-nonlinear-boundary-alignment-v1", "rows": rows,
            "audit_pairs": AUDIT, "error_limit": ERROR_LIMIT, "spread_limit": SPREAD_LIMIT,
            "source_sha256": sha256(prior).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.source.read_bytes()), indent=2, allow_nan=False)+"\n",
                           encoding="utf-8", newline="\n")
