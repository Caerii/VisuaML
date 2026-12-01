"""Test coordinate-sensitive inductive bias and reuse in learned factor networks."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np
import torch
from torch import nn

from evaluate_tensor_factor_transfer import CORES, true_factors
from interaction_contrast import witness_bound

OUT = Path(__file__).resolve().parents[1] / "evidence" / "factor-learning-bias.json"
IDENTITY = np.eye(2)
ROTATE = np.array([[1., -1.], [1., 1.]]) / np.sqrt(2)
FRAMES = {"native": IDENTITY, "rotated": ROTATE}
FAMILIES = ("native", "rotated", "curved", "mixed-phases")
MODELS = ("factor-native", "factor-rotated", "dense")
ANCHORED_MODEL = "factor-with-anchor"
SEEDS = (72111, 72112, 72113, 72114)
NOISE = .00012
STEPS = 1500
SCHEDULE = (100, 400, 900, STEPS)
BATCH = 96
TRAIN = 420
TARGET_TRAIN = 32
WIDTH = 16


def sample_disk(rng, count):
    angle = rng.uniform(0, 2*np.pi, count)
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1) * np.sqrt(rng.random((count, 1)))


def factors_at(points, frame, frequencies):
    x, y = (points @ frame).T
    left, right = (true_factors(v, f, 2) for v, f in zip((x, y), frequencies, strict=True))
    return left, right


def task_response(points, family, frequencies, core=CORES[1]):
    if family in ("curved", "mixed-phases"):
        base = np.sin(13 * points[:, 0] * points[:, 1])
        if family == "curved":
            return base
        u, v = (points @ ROTATE).T
        return base + .8 * np.sin(11 * u * v)
    left, right = factors_at(points, FRAMES[family], frequencies)
    return np.einsum("bi,ij,bj->b", left, core, right)


def mixed_table(oracle, frame, nodes):
    pairs = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 2)
    return oracle(pairs @ frame.T).reshape(len(nodes), len(nodes))


def anchored_table(table):
    center = len(table) // 2
    return table - table[:, center, None] - table[None, center, :] + table[center, center]


def observed_table(oracle, frame, nodes, rng):
    table = mixed_table(oracle, frame, nodes)
    return table + rng.uniform(-NOISE, NOISE, table.shape)


def frame_probe(oracle, rng):
    nodes = np.linspace(-.65, .65, 9)
    threshold = len(nodes) * witness_bound(2, NOISE)
    receipts = {}
    for name, frame in FRAMES.items():
        measured = observed_table(oracle, frame, nodes, rng)
        singular = np.linalg.svd(anchored_table(measured), compute_uv=False)
        middle = len(nodes) // 2
        raw_anchor = measured[middle, middle]
        axis_difference = float(max(np.max(np.abs(measured[:, middle] - raw_anchor)),
                                    np.max(np.abs(measured[middle] - raw_anchor))))
        receipts[name] = {"singular_values": singular.tolist(), "noise_bound": threshold,
                          "max_axis_difference": axis_difference, "axis_consistent_constant": axis_difference <= 2 * NOISE,
                          "rank_floor": int(np.count_nonzero(singular > threshold))}
    preferred = min(receipts, key=lambda name: (receipts[name]["rank_floor"], name))
    choice = "factor-" + preferred if receipts[preferred]["rank_floor"] <= 2 else "dense"
    return choice, receipts


def rotation(angle):
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array(((cosine, -sine), (sine, cosine)))


def blind_frame(seed):
    rng = np.random.default_rng(seed + 17002)
    angle = rng.uniform(.08, .73)
    frequencies = rng.uniform([4.2, 3.5], [7.2, 6.2], size=(2, 2))
    nodes = np.linspace(-.65, .65, 9)

    def oracle(points):
        left, right = factors_at(points, rotation(angle), frequencies)
        return np.einsum("bi,ij,bj->b", left, CORES[1], right)

    def residual(candidate):
        observed = observed_table(oracle, rotation(candidate), nodes, rng)
        values = np.linalg.svd(anchored_table(observed), compute_uv=False)
        return np.linalg.norm(values[2:])

    period = np.pi / 2
    step = period / 12
    choices = np.arange(12) * step
    best = min(choices, key=residual)
    for _ in range(5):
        choices = best + np.arange(-4, 5) * step / 4
        best = min(choices, key=residual)
        step /= 4
    discrepancy = (best - angle + period / 2) % period - period / 2
    fresh = np.linspace(-.69, .69, 17)
    native_spectrum = np.linalg.svd(anchored_table(mixed_table(oracle, IDENTITY, fresh)), compute_uv=False)
    recovered = np.linalg.svd(anchored_table(mixed_table(oracle, rotation(best), fresh)), compute_uv=False)
    return {"seed": seed, "true_angle_degrees": float(np.degrees(angle)),
            "found_angle_degrees": float(np.degrees(best % period)),
            "error_degrees_modulo_axis_swap": float(abs(np.degrees(discrepancy))),
            "raw_probes": 57 * len(nodes)**2, "native_fresh_tail": float(np.linalg.norm(native_spectrum[2:])),
            "recovered_fresh_tail": float(np.linalg.norm(recovered[2:]))}


class Sine(nn.Module):
    def forward(self, x):
        return x.sin()


def build_layer(input_size, output_size, scale, *, bias=True):
    layer = nn.Linear(input_size, output_size, bias=bias, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.uniform_(-scale, scale)
        if layer.bias is not None:
            layer.bias.zero_()
    return layer


class FactorNetwork(nn.Module):
    """Two learned scalar-input functions linked by a trainable bilinear core."""

    def __init__(self, frame, *, anchored=False):
        super().__init__()
        self.register_buffer("frame", torch.as_tensor(frame, dtype=torch.float64))
        self.left = nn.Sequential(build_layer(1, WIDTH, 7), Sine(), build_layer(WIDTH, 2, .28))
        self.right = nn.Sequential(build_layer(1, WIDTH, 7), Sine(), build_layer(WIDTH, 2, .28))
        self.core = nn.Parameter(torch.eye(2, dtype=torch.float64))
        self.bias = nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.anchored = anchored

    def features(self, points):
        coordinates = points @ self.frame
        left = self.left(coordinates[:, :1])
        right = self.right(coordinates[:, 1:])
        if self.anchored:
            origin = coordinates.new_zeros(1, 1)
            left = left - self.left(origin)
            right = right - self.right(origin)
        return (left[..., :, None] * right[..., None, :]).flatten(1)

    def forward(self, points):
        return self.features(points) @ self.core.flatten() + self.bias


class DenseNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(build_layer(2, WIDTH, 7), Sine(), build_layer(WIDTH, 5, .45), Sine())
        self.readout = build_layer(5, 1, .4)

    def features(self, points):
        return self.trunk(points)

    def forward(self, points):
        return self.readout(self.features(points)).squeeze(-1)


def errors(model, samples):
    with torch.no_grad():
        return {name: float(torch.mean((model(x) - y)**2)) for name, (x, y) in samples.items()}


def train(model, train_set, validation_set, batches):
    optimizer = torch.optim.Adam(model.parameters(), lr=.006)
    x, y = train_set
    best = None
    trajectory = []
    for step, batch in enumerate(batches, start=1):
        loss = (model(x[batch]) - y[batch]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in SCHEDULE:
            row = {"step": step, **errors(model, {"train": train_set, "validation": validation_set})}
            if best is None or row["validation"] < best[0]:
                best = row["validation"], deepcopy(model.state_dict()), step
            trajectory.append(row)
    model.load_state_dict(best[1])
    return model, trajectory, best[2]


def response_spectra(model):
    nodes = np.linspace(-.65, .65, 21)
    with torch.no_grad():
        out = lambda x: model(torch.from_numpy(x)).numpy()
        result = {name: np.linalg.svd(anchored_table(mixed_table(out, frame, nodes)), compute_uv=False)
                  for name, frame in FRAMES.items()}
    if isinstance(model, FactorNetwork):
        frame = "native" if torch.equal(model.frame, torch.eye(2, dtype=torch.float64)) else "rotated"
        assert result[frame][2] < 1e-11
    return {name: row[:8].tolist() for name, row in result.items()}


def transfer(model, family, frequencies, points, core):
    """Freeze a learned representation and refit just a new bilinear readout."""
    def design(x):
        with torch.no_grad():
            raw = model.features(torch.from_numpy(x)).numpy()
        return np.column_stack((np.ones(len(x)), raw))

    train, heldout = points
    a, b = design(train), design(heldout)
    target = task_response(train, family, frequencies, core)
    coefficients = np.linalg.lstsq(a, target, rcond=1e-8)[0]
    truth = task_response(heldout, family, frequencies, core)
    return {"coefficients": len(coefficients), "test_mse": float(np.mean((b@coefficients - truth)**2))}


def tensor_set(points, oracle):
    return torch.from_numpy(points), torch.from_numpy(oracle(points))


def case(family, seed):
    rng = np.random.default_rng(seed)
    frequencies = rng.uniform([4.2, 3.5], [7.2, 6.2], size=(2, 2))
    oracle = lambda x: task_response(x, family, frequencies)
    choice, receipts = frame_probe(oracle, rng)
    # Leave one combinations quadrant entirely out of training and validation.
    frame = FRAMES.get(family, IDENTITY)
    raw = sample_disk(rng, 4500)
    held = np.all(raw @ frame > 0., axis=1)
    training, validation, ordinary = np.split(raw[~held][:TRAIN + 220 + 1000], (TRAIN, TRAIN + 220))
    quadrant = raw[held][:1000]
    train_set, validation_set = (tensor_set(x, oracle) for x in (training, validation))
    tests = {name: tensor_set(x, oracle) for name, x in (("in_domain", ordinary), ("held_quadrant", quadrant))}
    batches = rng.integers(TRAIN, size=(STEPS, BATCH))
    target_points = (sample_disk(rng, TARGET_TRAIN), sample_disk(rng, 1000))
    core = rng.normal(size=(2, 2))
    result = {}
    anchor_candidate = choice != "dense" and receipts[choice.removeprefix("factor-")]["axis_consistent_constant"]
    models = (*MODELS, ANCHORED_MODEL) if anchor_candidate else MODELS
    for name in models:
        torch.manual_seed(seed)
        if name == ANCHORED_MODEL:
            model = FactorNetwork(FRAMES[choice.removeprefix("factor-")], anchored=True)
        else:
            model = DenseNetwork() if name == "dense" else FactorNetwork(FRAMES[name.removeprefix("factor-")])
        model, trajectory, checkpoint = train(model, train_set, validation_set, batches)
        result[name] = {"parameters": sum(p.numel() for p in model.parameters()),
                        "trajectory": trajectory, "checkpoint": checkpoint,
                        "test": errors(model, tests), "spectra": response_spectra(model)}
        if family in FRAMES:
            result[name]["reuse"] = transfer(model, family, frequencies, target_points, core)
    return {"family": family, "seed": seed, "chosen_model": choice, "probe": receipts, "models": result}


def evaluate(workers):
    tasks = tuple(product(FAMILIES, SEEDS))
    if workers == 1:
        cases = [case(family, seed) for family, seed in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            families, seeds = zip(*tasks, strict=True)
            cases = list(pool.map(case, families, seeds))
    summary = {}
    for family in FAMILIES:
        rows = [row for row in cases if row["family"] == family]
        summary[family] = {
            "choices": [row["chosen_model"] for row in rows],
            "models": {name: {
                "median_in_domain": float(np.median([r["models"][name]["test"]["in_domain"] for r in rows])),
                "median_held_quadrant": float(np.median([r["models"][name]["test"]["held_quadrant"] for r in rows])),
                **({"median_reuse_mse": float(np.median([r["models"][name]["reuse"]["test_mse"] for r in rows]))}
                    if family in FRAMES else {}),
            } for name in rows[0]["models"]}}
    nodes = np.linspace(-.65, .65, 21)
    u, v = np.meshgrid(nodes, nodes, indexing="ij")
    direct = np.sin(6.5*(u*u - v*v))
    left, right = 6.5*u*u, 6.5*v*v
    separated = np.sin(left) * (np.cos(right)-1) - (np.cos(left)-1) * np.sin(right)
    exact_error = float(np.max(np.abs(anchored_table(direct) - separated)))
    assert exact_error < 1e-14
    return {"format": "visuaml-factor-learning-bias-v1", "cases": cases, "summary": summary,
            "blind_frames": [blind_frame(seed) for seed in SEEDS],
            "curved_phase_factor_formula_error": exact_error,
            "configuration": {"steps": STEPS, "train_examples": TRAIN, "batch": BATCH,
                              "transfer_training": TARGET_TRAIN, "checkpoints": list(SCHEDULE)},
            "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                            "numpy": np.__version__, "threads": torch.get_num_threads()}}


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    parser.add_argument("--workers", type=int, default=1, help="train independent cases in parallel")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(1)
    report = evaluate(args.workers)
    if args.write:
        OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_text(encoding="utf-8")) == report
        print("Reproduced architecture decisions, learning trajectories, and all held-out outcomes.")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
