"""Recover hidden phase/radius coordinates and audit their scope under recurrence."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np
import torch

from evaluate_recurrent_polar_motifs import CONTROLS, FlexibleMap, compare, predictor, rollout, rotate, samples, signed_turn, teacher
from planar_latent_geometry import centered_jacobian, planar_geometry

OUT = Path(__file__).resolve().parents[1] / "evidence" / "latent-polar-geometry.json"
SEEDS = (84241, 84242, 84243, 84244, 84245, 84246, 84247, 84248)
LOCAL_NOISE = 1e-7
DATA_NOISE = 2e-5
CHART_THRESHOLD = .002
TRAIN_TRANSITIONS = 160
CHECK_TRANSITIONS = 128


def coordinate_map(seed, rng, family):
    stretch = rng.uniform(1.35, 2.65)
    shear = rng.uniform(-1., 1.)
    angle = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.array([[c,-s],[s,c]]) @ np.array([[stretch, shear], [0., 1/stretch]])
    if seed % 2:
        matrix[:, 0] *= -1
    inverse = np.linalg.inv(matrix)

    def encode(state):
        chart = state.copy()
        if family != "linear":
            chart[:, 0] += .65 * chart[:, 1]**2
        if family == "two-shears":
            chart[:, 1] -= .40 * chart[:, 0]**2
        return chart @ matrix.T

    def decode(latent):
        chart = latent @ inverse.T
        if family == "two-shears":
            chart[:, 1] += .40 * chart[:, 0]**2
        if family != "linear":
            chart[:, 0] -= .65 * chart[:, 1]**2
        return chart

    return encode, decode, inverse.T @ inverse


def noisy(readout, rng, error):
    def observe(x, mu):
        return readout(x, mu) + rng.uniform(-error, error, size=x.shape)
    return observe


def fit_polar(x, mu, y, *, locked_gain=None):
    r2 = np.sum(x*x, axis=1)
    design = np.column_stack((np.ones_like(mu), r2, mu, mu*r2))
    gain = locked_gain
    if gain is None:
        targets = np.linalg.norm(y, axis=1) / np.linalg.norm(x, axis=1)
        gain = np.linalg.lstsq(design, targets, rcond=1e-10)[0]
    angle = np.linalg.lstsq(design, signed_turn(x, y), rcond=1e-10)[0]
    return gain, angle


def predict_polar(x, mu, gain, turn):
    r2 = np.sum(x*x, axis=1)
    design = np.column_stack((np.ones_like(mu), r2, mu, mu*r2))
    return (design @ gain)[:, None] * rotate(x, design @ turn)


def chart_model(project, expand, training):
    x, mu, target = training
    gain, turn = fit_polar(project(x), mu, project(target))

    def predict(x, mu):
        return expand(predict_polar(project(x), mu, gain, turn))

    return predict, gain, turn


def fit_quadratic_chart(geometry, training):
    """Search an invertible shear with a quadratic displacement in one axis."""
    x, mu, target = training
    canonical, wanted = x @ geometry.chart.T, target @ geometry.chart.T

    def score(angle, strength):
        direction = np.array([np.cos(angle), np.sin(angle)])
        transverse = np.array([-direction[1], direction[0]])
        shift = lambda state: strength*((state @ transverse)**2)[:, None]*direction
        q, q_next = canonical-shift(canonical), wanted-shift(wanted)
        gain, turn = fit_polar(q, mu, q_next)
        predicted = predict_polar(q, mu, gain, turn)
        return float(np.linalg.norm(predicted+shift(predicted) - wanted))

    direction_step, strength_step = np.pi/24, .15
    choices = product(np.arange(24)*direction_step, np.arange(-6, 7)*strength_step)
    best = min(choices, key=lambda pair: score(*pair))
    for _ in range(7):
        choices = ((best[0] + i*direction_step/3, best[1] + j*strength_step/3)
                   for i, j in product(range(-3, 4), repeat=2))
        best = min(choices, key=lambda pair: score(*pair))
        direction_step /= 3
        strength_step /= 3
    angle, strength = best
    direction = np.array([np.cos(angle), np.sin(angle)])
    transverse = np.array([-direction[1], direction[0]])

    def shift(state):
        return strength*((state @ transverse)**2)[:, None]*direction

    def project(state):
        canonical = state @ geometry.chart.T
        return canonical-shift(canonical)

    def expand(state):
        return (state+shift(state)) @ geometry.inverse.T

    assert np.max(np.abs(expand(project(x)) - x)) < 1e-12
    return (project, expand), {"axis_angle": float(angle), "strength": float(strength), "candidates": 655}


def phase_edit(project, expand, encode, decode, observe, rng, original_gain, original_turn, starts, controls):
    x, mu = samples(rng, 16, train=True)
    hidden = encode(x)
    observed = observe(hidden, mu)
    gain, turn = fit_polar(project(hidden), mu, project(observed), locked_gain=original_gain)
    assert np.array_equal(gain.view(np.uint64), original_gain.view(np.uint64))

    def run(phase):
        return rollout(lambda q, m: decode(expand(predict_polar(project(encode(q)), m, gain, phase))),
                       starts, controls)

    before, after = run(original_turn), run(turn)
    reference = rollout(lambda q, m: teacher(q, m, "symmetric", phase_edit=True), starts, controls)
    return {"gain_preserved": True, "before": compare(before, reference, controls),
            "after": compare(after, reference, controls)}


def case(family, seed):
    rng = np.random.default_rng(seed)
    encode, decode, true_metric = coordinate_map(seed, rng, family)
    readout = lambda x, mu: encode(teacher(decode(x), mu, "symmetric"))
    derivative_readout = noisy(readout, rng, LOCAL_NOISE)
    geometries = []
    for control in (-.12, .19):
        derivative = centered_jacobian(lambda x: derivative_readout(x, np.full(len(x), control)), .02)
        inferred = planar_geometry(derivative)
        assert inferred is not None
        geometries.append(inferred)
    geometry = geometries[0]
    metrics = [float(np.linalg.norm(chart.metric-true_metric)/np.linalg.norm(true_metric)) for chart in geometries]
    agreement = float(np.linalg.norm(geometries[0].metric - geometries[1].metric) / np.linalg.norm(geometry.metric))
    observe = noisy(readout, rng, DATA_NOISE)
    train_x, mu = samples(rng, TRAIN_TRANSITIONS, train=True)
    x = encode(train_x)
    training = (x, mu, observe(x, mu))
    check_x, check_mu = samples(rng, CHECK_TRANSITIONS, train=False)
    check_mu[::4] = .34
    check_x = encode(check_x)
    truth = readout(check_x, check_mu)
    test_x, test_mu = samples(rng, CHECK_TRANSITIONS, train=False)
    test_mu[::4] = .34
    test_x = encode(test_x)
    test_truth = readout(test_x, test_mu)
    controls = np.repeat(CONTROLS, 8)
    starts = rotate(np.tile((.76, 0.), (len(controls), 1)), rng.uniform(0, np.pi/2, len(controls)))
    target = rollout(lambda x, mu: teacher(x, mu, "symmetric"), starts, controls)
    identity = lambda x: x
    linear_chart = (lambda x: x @ geometry.chart.T, lambda x: x @ geometry.inverse.T)
    chart_modes = {"recovered": linear_chart, "euclidean": (identity, identity)}
    results = {}

    def assess(project, expand):
        predict, gain, angle = chart_model(project, expand, training)
        estimated = predict(check_x, check_mu)
        relative = float(np.linalg.norm(estimated-truth)/np.linalg.norm(truth))
        test_error = float(np.linalg.norm(predict(test_x, test_mu)-test_truth)/np.linalg.norm(test_truth))
        path = rollout(lambda q, m: decode(predict(encode(q), m)), starts, controls)
        result = {"relative_error_visible": relative, "test_relative_error_visible": test_error,
                  "accepted": relative < CHART_THRESHOLD, "rollout": compare(path, target, controls)}
        return result, gain, angle

    for name, chart in chart_modes.items():
        results[name], _, _ = assess(*chart)
    chosen = None
    if results["recovered"]["accepted"]:
        chosen = "recovered"
    else:
        chart, parameters = fit_quadratic_chart(geometry, training)
        chart_modes["quadratic"] = chart
        results["quadratic"], _, _ = assess(*chart)
        results["quadratic"]["chart"] = parameters
        if results["quadratic"]["accepted"]:
            chosen = "quadratic"
    if chosen:
        project, expand = chart_modes[chosen]
        _, gain, angle = chart_model(project, expand, training)
        edited = noisy(lambda x, mu: encode(teacher(decode(x), mu, "symmetric", phase_edit=True)), rng, DATA_NOISE)
        results[chosen]["phase_edit"] = phase_edit(project, expand, encode, decode, edited, rng, gain, angle, starts, controls)
        results[chosen]["gain"] = gain.tolist()
        results[chosen]["angle"] = angle.tolist()
    return {"family": family, "seed": seed, "metric": geometry.metric.tolist(),
            "metric_relative_errors": metrics, "across_control_metric_relative_difference": agreement,
            "hidden_metric_condition": float(np.linalg.cond(true_metric)), "differential_probes": 16,
            "metric_equation_residual": geometry.residual, "chosen_chart": chosen, "models": results}


def audit_exact_controls():
    real = np.array([[.82,.19],[0.,.64]])
    structure = np.array([[0,-4],[.25,0]])
    derivative = .85*np.eye(2) + .25*structure
    chart = planar_geometry(derivative)
    target = np.diag([.25, 4.])
    assert np.allclose(chart.metric, target, rtol=1e-15, atol=1e-15)
    assert planar_geometry(real) is None
    return {"real_pair_rejected": True, "exact_metric_recovery_max_error": float(np.max(np.abs(chart.metric-target)))}


def audit_learned(family, seed):
    """Probe a trained dense dynamics network through its input/output interface."""
    rng = np.random.default_rng(seed + 24017)
    torch.manual_seed(seed)
    encode, decode, true_metric = coordinate_map(seed, rng, family)
    actual = lambda x, m: encode(teacher(decode(x), m, "symmetric"))
    model = FlexibleMap(equivariant=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=.004)
    x, control = samples(rng, 1500, train=True)
    x = encode(rotate(x, rng.uniform(0., 2*np.pi, len(x))))
    x, control, labels = map(torch.from_numpy, (x, control, actual(x, control)))
    for batch in rng.integers(len(x), size=(2400, 96)):
        loss = (model(x[batch], control[batch])-labels[batch]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    read = predictor(model)
    mu0 = -.12
    origin = float(np.linalg.norm(read(np.zeros((1, 2)), np.array([mu0]))))
    geometry = planar_geometry(centered_jacobian(lambda x: read(x, np.full(len(x), mu0)), .02))
    row = {"family": family, "seed": seed, "origin_output_norm": origin,
           "complex_pair_observed": geometry is not None}
    if geometry is None:
        return row
    train_x, train_control = samples(rng, TRAIN_TRANSITIONS, train=True)
    train_x = encode(train_x)
    training = (train_x, train_control, read(train_x, train_control))
    test_x, test_control = samples(rng, CHECK_TRANSITIONS, train=False)
    test_x = encode(test_x)
    observed = read(test_x, test_control)
    recovered, _, _ = chart_model(lambda z: z @ geometry.chart.T, lambda z: z @ geometry.inverse.T, training)
    accuracy = lambda prediction: float(np.linalg.norm(prediction-observed)/np.linalg.norm(observed))
    true = actual(test_x, test_control)
    row.update({"teacher_relative_prediction_error": float(np.linalg.norm(observed-true)/np.linalg.norm(true)),
                "metric_relative_error_vs_teacher": float(np.linalg.norm(
                    geometry.metric-true_metric)/np.linalg.norm(true_metric)),
                "linear_surrogate_relative_error": accuracy(recovered(test_x, test_control))})
    chart, _ = fit_quadratic_chart(geometry, training)
    fitted, _, _ = chart_model(*chart, training)
    row["quadratic_surrogate_relative_error"] = accuracy(fitted(test_x, test_control))
    return row


def evaluate():
    families = ("linear", "warped", "two-shears")
    rows = [case(family, seed) for family, seed in product(families, SEEDS)]
    summary = {}
    for family in families:
        group = [r for r in rows if r["family"] == family]
        summary[family] = {
            "median_origin_metric_relative_error": float(np.median([r["metric_relative_errors"][0] for r in group])),
            "models": {name: {
                "accepted": sum(r["models"][name]["accepted"] for r in group if name in r["models"]),
                "median_relative_one_step_error": float(np.median([
                    r["models"][name]["test_relative_error_visible"] for r in group if name in r["models"]])),
                "escaped": sum(r["models"][name]["rollout"]["escaped"] for r in group if name in r["models"]),
            } for name in dict.fromkeys(name for row in group for name in row["models"])}}
    return {"format": "visuaml-latent-polar-geometry-v1", "cases": rows, "summary": summary,
            "configuration": {"local_noise_per_coordinate": LOCAL_NOISE, "data_noise_per_coordinate": DATA_NOISE,
                              "training_transitions": TRAIN_TRANSITIONS, "check_transitions": CHECK_TRANSITIONS,
                              "relative_validation_cap": CHART_THRESHOLD, "dense_training_updates": 2400},
            "exact_controls": audit_exact_controls(), "learned_networks": [
                audit_learned(family, seed) for family, seed in product(("linear", "warped"), SEEDS[:2])],
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "torch": str(torch.__version__), "threads": torch.get_num_threads()}}


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    opts = parser.parse_args()
    torch.set_num_threads(1)
    report = evaluate()
    if opts.write:
        OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if opts.reload:
        assert json.loads(OUT.read_text(encoding="utf-8")) == report
        print("Reproduced latent metrics, validation gates, and recurrent phase edits.")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
