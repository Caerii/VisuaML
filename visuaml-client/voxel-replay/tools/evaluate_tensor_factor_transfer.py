"""Probe reusable factor spaces and transfer them to new interaction circuits."""
from argparse import ArgumentParser
import json
from pathlib import Path
import platform

import numpy as np
import torch
from numpy.polynomial.chebyshev import chebfit
from torch import nn

from tensor_cross_factors import evaluate_factors, recover_cross

OUT = Path(__file__).resolve().parents[1] / "evidence" / "tensor-factor-transfer.json"
SIZE = 41
NODES = -np.cos(np.linspace(0., np.pi, SIZE))
NODES[SIZE // 2] = 0.
PILOT = tuple(range(0, SIZE, 5))
NOISE = .00012
ANCHOR = SIZE // 2
DEGREE = 24
SEEDS = (65021, 65022, 65023, 65024, 65025, 65026)
TRAIN_N = 32
VALID_N = 96
BOUND = .002
CORES = (np.array([[1.3]]), np.array([[1.0, -.54], [.42, .82]]))
RIDGE = (0., .0001, .003, .03, .3, 3.)


class Observations:
    def __init__(self, readout, rng):
        self.readout = readout
        self.rng = rng
        self.raw = {}
        self.interactions = set()

    def read(self, rows, columns):
        requests = [(i, j) for i in rows for j in columns]
        self.interactions.update(requests)
        raw_keys = set(requests) | {(i, ANCHOR) for i in rows} | {(ANCHOR, j) for j in columns} | {(ANCHOR, ANCHOR)}
        unseen = sorted(raw_keys - self.raw.keys())
        if unseen:
            i, j = zip(*unseen, strict=True)
            noise = self.rng.uniform(-NOISE, NOISE, len(unseen))
            result = self.readout(NODES[list(i)], NODES[list(j)]) + noise
            self.raw.update(zip(unseen, result.tolist(), strict=True))
        values = [self.raw[i, j] - self.raw[i, ANCHOR] - self.raw[ANCHOR, j] + self.raw[ANCHOR, ANCHOR]
                  for i, j in requests]
        return np.array(values).reshape(len(rows), len(columns))


def true_factors(x, frequencies, rank):
    components = [np.sin(frequencies[0] * x)]
    if rank == 2:
        components.append(np.cos(frequencies[1] * x) - 1.)
    return np.stack(components, axis=-1)


def fixed_factors(x, rank):
    return np.stack((x, np.tanh(1.7 * x), x**2), axis=-1)[..., :rank]


def hidden_source(fx, fy, rank):
    def readout(x, y):
        left = true_factors(x, fx, rank)
        right = true_factors(y, fy, rank)
        return .2 + .7 * x**2 - .18 * y + np.einsum("...i,ij,...j->...", left, CORES[rank - 1], right)
    return readout


def source_interaction(readout, x, y):
    zero_x, zero_y = np.zeros_like(x), np.zeros_like(y)
    return readout(x, y) - readout(x, zero_y) - readout(zero_x, y) + readout(zero_x, zero_y)


def target_response(points, fx, fy, rank, core, *, novel):
    x, y, z = points.T
    if novel:
        fx, fy = (fx[0] + 4., fx[1] + 4.), (fy[0] + 5., fy[1] + 5.)
    left, right = true_factors(x, fx, rank), true_factors(y, fy, rank)
    gate = np.stack((z, z**2), axis=1)
    return .12 + np.einsum("bi,bj,bk,ijk->b", left, right, gate, core)


def polynomial_features(points, left, right):
    x, y, z = points.T
    gate = np.stack((z, z**2), axis=-1)
    combined = np.einsum("bi,bj,bk->bijk", left(x), right(y), gate).reshape(len(x), -1)
    return np.column_stack((np.ones_like(x), combined))


def select_coefficients(matrices, targets):
    x, validation, test = matrices
    y, validate_y, test_y = targets
    left, singular, right = np.linalg.svd(x, full_matrices=False)
    monomials = left.T @ y
    reciprocal = np.divide(1., singular, out=np.zeros_like(singular), where=singular > 1e-9 * singular[0])
    factors = [reciprocal, *(singular / (singular**2 + lam) for lam in RIDGE[1:])]
    candidates = right.T @ (np.stack(factors, axis=1) * monomials[:, None])
    losses = np.mean((validation @ candidates - validate_y[:, None])**2, axis=0)
    choice = int(np.argmin(losses))
    return {"parameters": len(candidates), "validation_mse": float(losses[choice]),
            "test_mse": float(np.mean((test @ candidates[:, choice] - test_y)**2)),
            "accepted": bool(losses[choice] < BOUND), "ridge": RIDGE[choice]}


def fourier_features(points):
    frequencies = np.arange(3.5, 8.01, .5)

    def basis(x):
        angle = x[:, None] * frequencies
        return np.column_stack((np.sin(angle), np.cos(angle) - 1.))

    return polynomial_features(points, basis, basis)


def select_fourier_columns(design, observed, count):
    """Greedy sparse control, using only the target's training examples."""
    scale = np.maximum(np.linalg.norm(design, axis=0), 1e-12)
    selected = [0]
    for _ in range(count):
        sub = design[:, selected]
        coef = np.linalg.lstsq(sub, observed, rcond=1e-9)[0]
        score = np.abs(design.T @ (observed - sub @ coef)) / scale
        score[selected] = -np.inf
        selected.append(int(np.argmax(score)))
    return selected


def transfer(factors, fx, fy, rank, rng, *, novel):
    core = rng.normal(size=(rank, rank, 2))
    data = [rng.uniform(-1., 1., size=(count, 3)) for count in (TRAIN_N, VALID_N, 4096)]
    outputs = [target_response(points, fx, fy, rank, core, novel=novel) for points in data]
    choices = {
        "harvested": (lambda x: evaluate_factors(x, factors.left), lambda y: evaluate_factors(y, factors.right)),
        "fixed_matched": (lambda x: fixed_factors(x, rank), lambda y: fixed_factors(y, rank)),
        "fixed_full": (lambda x: fixed_factors(x, 3), lambda y: fixed_factors(y, 3)),
    }
    measures = {}
    for name, (left, right) in choices.items():
        matrices = [polynomial_features(points, left, right) for points in data]
        measures[name] = select_coefficients(matrices, outputs)
    # Frequency-rich baseline gets the same learned coefficient count as the harvested space.
    basis = [fourier_features(points) for points in data]
    selected = select_fourier_columns(basis[0], outputs[0], 2 * rank**2)
    measures["fourier_matched"] = select_coefficients([matrix[:, selected] for matrix in basis], outputs)
    return measures


def case(family, seed):
    rng = np.random.default_rng(seed)
    rank = 1 if family == "one-factor" else 2
    f, g = rng.uniform([4.4, 3.7], [7.7, 6.1], size=(2, 2))
    readout = hidden_source(f, g, rank)
    measured = Observations(readout, rng)
    found = recover_cross(NODES, measured.read, PILOT, error_bound=4 * NOISE, max_rank=3, degree=DEGREE)
    sparse_counts = {"raw": len(measured.raw), "interaction": len(measured.interactions)}
    x, y = rng.uniform(-1, 1, size=(2, 4096))
    expected = source_interaction(readout, x, y)
    sparse_error = float(np.mean((found.evaluate(x, y) - expected)**2))
    indices = tuple(range(SIZE))
    dense = measured.read(indices, indices)
    u, s, v = np.linalg.svd(dense, full_matrices=False)
    left = evaluate_factors(x, chebfit(NODES, u[:, :rank], DEGREE))
    right = evaluate_factors(y, chebfit(NODES, v[:rank].T, DEGREE))
    dense_error = float(np.mean((np.sum(left * s[:rank] * right, axis=1) - expected)**2))
    assert found.certified_rank_floor == len(found.pivots) == rank
    return {"family": family, "seed": seed, "rank_floor": found.certified_rank_floor,
            "pilot_singular_values": list(found.pilot_singular_values), "pivots": [list(pair) for pair in found.pivots],
            "counts": sparse_counts, "dense_raw": len(measured.raw), "source_mse": sparse_error,
            "dense_source_mse": dense_error, "frequencies": [f.tolist(), g.tolist()],
            "factors": {"left": found.left.tolist(), "core": found.core.tolist(), "right": found.right.tolist()},
            "transfer": transfer(found, f, g, rank, rng, novel=False),
            "novel": transfer(found, f, g, rank, rng, novel=True)}


def unresolved_control(seed):
    rng = np.random.default_rng(seed)
    readout = lambda x, y: .2 * x + np.sin(13. * x * y)
    measured = Observations(readout, rng)
    estimate = recover_cross(NODES, measured.read, PILOT, error_bound=4 * NOISE, max_rank=3, degree=DEGREE)
    x, y = rng.uniform(-1, 1, size=(2, 4096))
    loss = float(np.mean((estimate.evaluate(x, y) - source_interaction(readout, x, y))**2))
    assert estimate.certified_rank_floor > 3
    return {"seed": seed, "pilot_rank_floor": estimate.certified_rank_floor,
            "limited_cross_mse": loss, "raw_count": len(measured.raw)}


def audit_pilot_blind_spot():
    pilot_nodes = NODES[list(PILOT)]

    def hidden_bump(x):
        return np.prod(x[..., None] - pilot_nodes, axis=-1)

    def read(rows, columns):
        return hidden_bump(NODES[list(rows)])[:, None] * NODES[list(columns)]

    estimate = recover_cross(NODES, read, PILOT, error_bound=0., max_rank=3, degree=DEGREE)
    x = np.array([NODES[1], NODES[2]])
    y = np.array([.5, -.75])
    truth = hidden_bump(x) * y
    assert estimate.certified_rank_floor == 0 and np.all(truth != 0)
    assert np.array_equal(estimate.evaluate(x, y), np.zeros_like(x))
    return {"pilot_rank_floor": 0, "true_off_pilot_nonzero": int(np.count_nonzero(truth))}


def audit_learned(seed):
    rng = np.random.default_rng(seed + 751)
    f, g = rng.uniform([4.4, 3.7], [7.7, 6.1], size=(2, 2))
    teacher = hidden_source(f, g, 2)
    torch.manual_seed(seed)
    network = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    optimizer = torch.optim.Adam(network.parameters(), lr=.004)
    for _ in range(2200):
        points = rng.uniform(-1, 1, size=(192, 2)).astype(np.float32)
        labels = teacher(*points.T).astype(np.float32)
        loss = (network(torch.from_numpy(points)).squeeze(-1) - torch.from_numpy(labels)).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    network.eval()

    @torch.no_grad()
    def response(x, y):
        values = np.column_stack((x, y)).astype(np.float32)
        return network(torch.from_numpy(values)).squeeze(-1).numpy().astype(np.float64)

    observed = Observations(response, rng)
    estimate = recover_cross(NODES, observed.read, PILOT, error_bound=4 * NOISE, max_rank=3, degree=DEGREE)
    x, y = rng.uniform(-1, 1, size=(2, 4096))
    target = source_interaction(teacher, x, y)
    actual = source_interaction(response, x, y)
    return {"seed": seed, "pilot_rank_floor": estimate.certified_rank_floor, "raw_count": len(observed.raw),
            "network_mse_vs_teacher": float(np.mean((actual - target)**2)),
            "cross_mse_vs_network": float(np.mean((estimate.evaluate(x, y) - actual)**2))}


def evaluate():
    runs = [case(family, seed) for family in ("one-factor", "two-factors") for seed in SEEDS]
    controls = [unresolved_control(seed) for seed in SEEDS]
    summaries = {}
    for family in ("one-factor", "two-factors"):
        group = [row for row in runs if row["family"] == family]
        summaries[family] = {
            "median_raw_count": float(np.median([row["counts"]["raw"] for row in group])),
            "median_source_mse": float(np.median([row["source_mse"] for row in group])),
            "median_dense_mse": float(np.median([row["dense_source_mse"] for row in group])),
            "median_transfer_mse": {name: float(np.median([row["transfer"][name]["test_mse"] for row in group]))
                                    for name in group[0]["transfer"]},
            "accepted_transfers": sum(row["transfer"]["harvested"]["accepted"] for row in group),
            "rejected_novel": sum(not row["novel"]["harvested"]["accepted"] for row in group),
        }
    return {"format": "visuaml-tensor-factor-transfer-v1", "summary": summaries,
            "runs": runs, "nonseparable_control": controls, "pilot_blind_spot": audit_pilot_blind_spot(),
            "learned_networks": [audit_learned(seed) for seed in SEEDS[:3]], "configuration": {
                "nodes": SIZE, "pilot_per_axis": len(PILOT), "degree": DEGREE, "noise_cap": NOISE,
                "fit_examples": TRAIN_N, "validation_examples": VALID_N, "acceptance_mse": BOUND},
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "torch": str(torch.__version__), "threads": torch.get_num_threads()}}


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = evaluate()
    if args.write:
        OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if args.reload:
        assert report == json.loads(OUT.read_text(encoding="utf-8"))
        print("Reproduced factor rank, probe counts, and all held-out transfers.")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
