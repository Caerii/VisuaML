"""Decompose stability and phase error in learned iterated maps."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np
import torch
from torch import nn

OUT = Path(__file__).resolve().parents[1] / "evidence" / "recurrent-polar-motifs.json"
SEEDS = (96031, 96032, 96033, 96034)
FAMILIES = ("symmetric", "anisotropic")
MODELS = ("dense", "equivariant", "polar")
STEPS = 900
HORIZON = 256
NOISE = .0002
CONTROLS = (-.16, .04, .17, .34)


def rotate(x, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((c*x[:, 0] - s*x[:, 1], s*x[:, 0] + c*x[:, 1]), axis=-1)


def teacher(x, mu, variant, *, phase_edit=False):
    r2 = np.sum(x**2, axis=1)
    gain = 1 + mu - (.58 + .08*mu)*r2
    theta = .31 + .28*mu + (.36 - .07*mu)*r2
    if phase_edit:
        theta += .11 - .24*mu + .09*r2
    output = gain[:, None]*rotate(x, theta)
    if variant == "anisotropic":
        output += np.column_stack((.16*x[:, 0]**2, -.11*x[:, 0]*x[:, 1]))
    return output


def samples(rng, n, *, train):
    r = rng.uniform(.04, .9, n)
    angle = rng.uniform(np.pi/2, 2*np.pi, n) if train else rng.uniform(0., np.pi/2, n)
    x = r[:, None]*np.column_stack((np.cos(angle), np.sin(angle)))
    return x, rng.uniform(-.19, .28, n)


def signed_turn(x, y):
    cross = x[:, 0]*y[:, 1] - x[:, 1]*y[:, 0]
    return np.arctan2(cross, np.sum(x*y, axis=1))


def equivariance_probe(family, rng):
    x, mu = samples(rng, 32, train=False)
    theta = rng.uniform(.1, 2*np.pi, len(x))

    def observe(points):
        direction = rng.uniform(0, 2*np.pi, len(x))
        displacement = rng.uniform(0, NOISE, len(x))[:, None]
        return teacher(points, mu, family) + displacement*np.column_stack((np.cos(direction), np.sin(direction)))

    contrast = observe(rotate(x, theta)) - rotate(observe(x), theta)
    maximum = float(np.max(np.linalg.norm(contrast, axis=1)))
    return {"max_norm": maximum, "noise_bound": 2*NOISE, "refuted": maximum > 2*NOISE,
            "proposed_model": "dense" if maximum > 2*NOISE else "polar"}


def rotate_tensor(x, theta):
    sin, cos = theta.sin(), theta.cos()
    return torch.stack((cos*x[:, 0] - sin*x[:, 1], sin*x[:, 0] + cos*x[:, 1]), dim=-1)


class PolarMap(nn.Module):
    """Separate a cubic radius update from a radius-dependent phase increment."""
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor([[1., .35], [0., 0.]], dtype=torch.float64))
        self.angle = nn.Parameter(torch.tensor([[.25, .20], [0., 0.]], dtype=torch.float64))

    def components(self, x, mu):
        r2 = x.square().sum(dim=1)
        control = torch.stack((torch.ones_like(mu), mu), dim=-1)
        a, b = (control @ self.gain).unbind(dim=1)
        omega, shear = (control @ self.angle).unbind(dim=1)
        return a - b*r2, omega + shear*r2

    def forward(self, x, mu):
        gain, angle = self.components(x, mu)
        return gain[:, None]*rotate_tensor(x, angle)


class FlexibleMap(nn.Module):
    def __init__(self, equivariant):
        super().__init__()
        self.equivariant = equivariant
        self.network = nn.Sequential(nn.Linear(2 if equivariant else 3, 24, dtype=torch.float64),
                                     nn.SiLU(), nn.Linear(24, 20, dtype=torch.float64),
                                     nn.SiLU(), nn.Linear(20, 2, dtype=torch.float64))

    def forward(self, x, mu):
        if self.equivariant:
            r2 = x.square().sum(dim=1)
            strength = self.network(torch.stack((r2, mu), dim=-1))
            perpendicular = torch.stack((-x[:, 1], x[:, 0]), dim=-1)
            return (1 + strength[:, :1])*x + strength[:, 1:]*perpendicular
        return x + self.network(torch.column_stack((x, mu)))


def fit_model(name, seed, x, mu, y, batches):
    torch.manual_seed(seed)
    model = PolarMap() if name == "polar" else FlexibleMap(name == "equivariant")
    optimizer = torch.optim.Adam(model.parameters(), lr=.007)
    x, mu, y = map(torch.from_numpy, (x, mu, y))
    for take in batches:
        objective = (model(x[take], mu[take]) - y[take]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
    model.eval()
    return model


def predictor(model):
    @torch.no_grad()
    def predict(x, mu):
        return model(torch.from_numpy(x), torch.from_numpy(mu)).numpy()
    return predict


def rollout(readout, x, mu):
    current = x.copy()
    rotation = np.zeros(len(x))
    path = [np.linalg.norm(current, axis=1)]
    for _ in range(HORIZON):
        next_x = readout(current, mu)
        # Bound the reporting harness for divergent model trajectories.
        if not np.isfinite(next_x).all() or np.max(np.abs(next_x)) > 100:
            return None
        rotation += signed_turn(current, next_x)
        path.append(np.linalg.norm(next_x, axis=1))
        current = next_x
    return np.stack(path), rotation


def compare(path, reference, mu):
    if path is None:
        return {"escaped": True}
    radii, angles = path
    true_radii, true_angles = reference
    moving = mu > 0
    return {"escaped": False, "final_radius_mae": float(np.mean(np.abs(radii[-1] - true_radii[-1]))),
            "trajectory_radius_mae": float(np.mean(np.abs(radii - true_radii))),
            "positive_control_phase_mae": float(np.mean(np.abs(angles[moving] - true_angles[moving]))),
            "final_radius_by_control": [float(np.median(radii[-1, mu == value])) for value in CONTROLS]}


def radial_tube(gain, mu):
    a, b = np.array([1., mu]) @ gain
    if a <= 1 or b <= 0:
        return {"valid": False}
    equilibrium = float(np.sqrt((a - 1)/b))
    lo, hi = .95*equilibrium, 1.05*equilibrium
    maximum_derivative, minimum_derivative = a - 3*b*lo**2, a - 3*b*hi**2

    def radial(r):
        return (a - b*r*r)*r

    valid = bool(0 <= minimum_derivative <= maximum_derivative < 1 and
                 lo <= radial(lo) <= radial(hi) <= hi)
    return {"valid": valid, "fixed_radius": equilibrium, "interval": [lo, hi],
            "derivative_bounds": [minimum_derivative, maximum_derivative]}


def cycle_jacobian(model, mu, radius):
    """Independently differentiate the one-step ruler in radius/phase coordinates."""
    control = torch.tensor([mu], dtype=torch.float64)
    point = torch.tensor([radius, .61], dtype=torch.float64)

    def step(polar):
        r, theta = polar
        x = (r * torch.stack((theta.cos(), theta.sin())))[None]
        output = model(x, control)[0]
        return torch.linalg.vector_norm(output), torch.atan2(output[1], output[0])

    def packed(polar):
        return torch.stack(step(polar))

    derivative = torch.func.jacrev(packed)(point).detach().numpy()
    a, b = np.array([1., mu]) @ model.gain.detach().numpy()
    _, shear = np.array([1., mu]) @ model.angle.detach().numpy()
    radial_eigenvalue = a - 3*b*radius**2
    expected = np.array([[radial_eigenvalue, 0.], [2*shear*radius, 1.]])
    maximum_error = float(np.max(np.abs(derivative - expected)))
    assert maximum_error < 1e-11
    return {"radius_multiplier": float(radial_eigenvalue), "phase_multiplier": 1.,
            "radius_to_phase_derivative": float(2*shear*radius), "max_check_error": maximum_error}


def edit_phase(model, rng, starts, controls):
    x, mu = samples(rng, 16, train=True)
    target = teacher(x, mu, "symmetric", phase_edit=True)
    target += rng.uniform(-.0001, .0001, target.shape)
    r2 = np.sum(x*x, axis=1)
    features = np.column_stack((np.ones_like(mu), r2, mu, mu*r2))
    angle = np.linalg.lstsq(features, signed_turn(x, target), rcond=None)[0].reshape(2, 2)
    old_gain = model.gain.detach().numpy().copy()
    wanted = rollout(lambda pos, control: teacher(pos, control, "symmetric", phase_edit=True), starts, controls)
    before = rollout(predictor(model), starts, controls)
    # Test the actual phase intervention on the frozen radial law.
    with torch.no_grad():
        model.angle.copy_(torch.from_numpy(angle))
    assert np.array_equal(old_gain.view(np.uint64), model.gain.detach().numpy().view(np.uint64))
    actual = rollout(predictor(model), starts, controls)
    radius_drift = float(np.max(np.abs(actual[0] - before[0])))
    assert radius_drift < 1e-12
    # Direct comparison: use the same transitions to also re-estimate the radial law.
    magnitude = np.linalg.norm(target, axis=1) / np.linalg.norm(x, axis=1)
    fitted_gain = np.linalg.lstsq(features*(1, -1, 1, -1), magnitude, rcond=None)[0].reshape(2, 2)
    with torch.no_grad():
        model.gain.copy_(torch.from_numpy(fitted_gain))
    joint = rollout(predictor(model), starts, controls)
    return {"examples": len(x), "gain_preserved": True, "max_radius_change": radius_drift,
            "unedited_rollout": compare(before, wanted, controls),
            "edited_rollout": compare(actual, wanted, controls),
            "joint_refit_rollout": compare(joint, wanted, controls)}


def phase_error_control():
    delta = .005
    mu = np.full(8, .17)
    equilibrium = np.sqrt(.17/(.58 + .08*.17))
    starts = rotate(np.tile((equilibrium, 0.), (8, 1)), np.linspace(0, 2*np.pi, 8))
    teacher_map = lambda x, m: teacher(x, m, "symmetric")
    edited_map = lambda x, m: rotate(teacher_map(x, m), delta)
    first = float(np.mean((teacher_map(starts, mu) - edited_map(starts, mu))**2))
    reference, edited = rollout(teacher_map, starts, mu), rollout(edited_map, starts, mu)
    phase = edited[1] - reference[1]
    max_radius = float(np.max(np.abs(reference[0] - edited[0])))
    assert np.max(np.abs(phase - HORIZON*delta)) < 1e-11
    assert max_radius < 1e-13
    return {"one_step_mse": first, "phase_difference_radians": float(np.mean(phase)),
            "maximum_radius_difference": max_radius, "per_step_phase_bias": delta}


def radial_error_control():
    mu, epsilon = .17, .001
    gain = np.array([[1., .58], [1., .08]])
    tube = radial_tube(gain, mu)
    assert tube["valid"]
    lower, upper = tube["interval"]
    a, b = np.array([1., mu]) @ gain
    contraction = tube["derivative_bounds"][1]
    updated = lambda r: (a - b*r*r)*r
    assert lower <= updated(lower) + epsilon <= updated(upper) + epsilon <= upper
    reference = perturbed = lower
    bound = largest = 0.
    for _ in range(HORIZON):
        reference, perturbed = updated(reference), updated(perturbed) + epsilon
        bound = contraction*bound + epsilon
        error = abs(reference - perturbed)
        largest = max(largest, error)
        assert error <= bound + 1e-14
    return {"horizon": HORIZON, "one_step_radial_bias": epsilon, "contraction": contraction,
            "max_observed_error": largest, "uniform_error_bound": epsilon/(1 - contraction)}


def run_case(family, seed):
    rng = np.random.default_rng(seed)
    probe = equivariance_probe(family, rng)
    x, mu = samples(rng, 480, train=True)
    y = teacher(x, mu, family)
    batches = rng.integers(len(x), size=(STEPS, 96))
    check, check_mu = samples(rng, 512, train=False)
    check_mu[::4] = .34
    truth = teacher(check, check_mu, family)
    controls = np.repeat(CONTROLS, 12)
    starts = rotate(np.tile((.76, 0.), (len(controls), 1)), rng.uniform(0, np.pi/2, len(controls)))
    reference = rollout(lambda x, m: teacher(x, m, family), starts, controls)
    report = {}
    for name in MODELS:
        model = fit_model(name, seed, x, mu, y, batches)
        predict = predictor(model)
        row = {"parameters": sum(p.numel() for p in model.parameters()),
               "one_step_mse": float(np.mean((predict(check, check_mu) - truth)**2)),
               "rollout": compare(rollout(predict, starts, controls), reference, controls)}
        if name == "polar":
            gain = model.gain.detach().numpy().copy()
            row["fitted_gain"] = gain.tolist()
            row["near_origin_crossing_mu"] = float((1 - gain[0, 0])/gain[1, 0])
            row["radial_tubes"] = [radial_tube(gain, m) for m in CONTROLS if m > 0]
            if family == "symmetric":
                row["cycle_jacobians"] = [cycle_jacobian(model, m, tube["fixed_radius"])
                                          for m, tube in zip(CONTROLS[1:], row["radial_tubes"], strict=True)]
                row["phase_edit"] = edit_phase(model, rng, starts, controls)
        report[name] = row
    return {"family": family, "seed": seed, "probe": probe, "models": report}


def evaluate(workers):
    tasks = tuple(product(FAMILIES, SEEDS))
    if workers == 1:
        rows = [run_case(family, seed) for family, seed in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            rows = list(pool.map(run_case, *zip(*tasks, strict=True)))
    summary = {}
    for family in FAMILIES:
        cases = [row for row in rows if row["family"] == family]
        summary[family] = {}
        for name in MODELS:
            records = [c["models"][name] for c in cases]
            valid = [r["rollout"] for r in records if not r["rollout"]["escaped"]]
            summary[family][name] = {
                "median_one_step_mse": float(np.median([r["one_step_mse"] for r in records])),
                "escaped": len(records)-len(valid),
                **({f"median_{key}": float(np.median([r[key] for r in valid]))
                    for key in ("final_radius_mae", "positive_control_phase_mae")} if valid else {}),
            }
    return {"format": "visuaml-recurrent-polar-motifs-v1", "cases": rows, "summary": summary,
            "phase_error_control": phase_error_control(), "radial_error_control": radial_error_control(),
            "controls": list(CONTROLS),
            "horizon": HORIZON, "steps": STEPS, "environment": {"python": platform.python_version(),
                "torch": str(torch.__version__), "numpy": np.__version__, "threads": torch.get_num_threads()}}


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(1)
    report = evaluate(args.workers)
    if args.write:
        OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_text(encoding="utf-8")) == report
        print("Reproduced model probes, 256-step rollouts, and phase controls.")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
