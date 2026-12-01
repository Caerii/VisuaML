"""Benchmark alignment-aware local motif composition and learning forecasts."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

from spectral_interface import ResidualJacobian, compose_fingerprint

OUT = Path(__file__).resolve().parents[1] / "evidence" / "spectral-composition.json"
DEPTH = 12
GAIN = .20
FAMILIES = ("aligned", "spread", "rotating", "random")


class Stack(nn.Module):
    def __init__(self, directions, input_directions=None):
        super().__init__()
        self.register_buffer("output_directions", torch.from_numpy(directions))
        self.register_buffer("input_directions", torch.from_numpy(directions if input_directions is None else input_directions))

    def forward(self, x):
        for out, inp in zip(self.output_directions, self.input_directions, strict=True):
            x = x+GAIN*out*torch.tanh(x @ inp)[..., None]
        return x

    def interfaces(self, state):
        result = []
        for out, inp in zip(self.output_directions, self.input_directions, strict=True):
            response = torch.tanh(state @ inp)
            result.append(ResidualJacobian((GAIN*(1-response.square())*out).numpy()[:, None],
                                           inp.numpy()[:, None]))
            state = state+GAIN*out*response
        return result


def axes(width, family, rng):
    basis, _ = np.linalg.qr(rng.normal(size=(width, DEPTH)))
    if family == "aligned":
        return np.tile(basis[:, 0], (DEPTH, 1))
    if family == "spread":
        return basis.T.copy()
    if family == "rotating":
        theta = np.linspace(0, np.pi/2, DEPTH)
        return np.cos(theta)[:, None]*basis[:, 0]+np.sin(theta)[:, None]*basis[:, 1]
    random = rng.normal(size=(DEPTH, width))
    return random/np.linalg.norm(random, axis=1, keepdims=True)


def loss_curve(model, jacobian, target, steps=12):
    """Fit a prompt vector through a frozen nonlinear stack near the origin."""
    inputs = torch.zeros_like(target, requires_grad=True)
    linear = torch.zeros_like(target)
    step_size = float(torch.linalg.matrix_norm(jacobian, ord=2))**-2
    baseline = float(target.square().sum())
    actual, predicted = [], []
    for step in range(steps+1):
        output = model(inputs)
        loss = (output-target).square().sum()/2
        actual.append(2*float(loss.detach())/baseline)
        residual = jacobian @ linear-target
        predicted.append(float(residual.square().sum())/baseline)
        if step == steps:
            break
        (grad,) = torch.autograd.grad(loss, inputs)
        with torch.no_grad():
            inputs -= step_size*grad
            linear -= step_size*(jacobian.T @ residual)
    return {"observed": actual, "linear_prediction": predicted,
            "worst_absolute_gap": max(abs(x-y) for x, y in zip(actual, predicted, strict=True))}


def dense_singular(blocks):
    width = blocks[0].input_directions.shape[0]
    product = np.eye(width)
    for block in blocks:
        product = (np.eye(width)+block.output_directions @ block.input_directions.T) @ product
    return np.linalg.svd(product, compute_uv=False)


def trial(width, family, seed):
    rng = np.random.default_rng(seed)
    model = Stack(axes(width, family, rng))
    zero = torch.zeros(width, dtype=torch.float64)
    blocks = model.interfaces(zero)
    fingerprint = compose_fingerprint(blocks)
    jacobian = torch.func.jacfwd(model)(zero)
    exact = torch.linalg.svdvals(jacobian).numpy()
    assert np.max(np.abs(fingerprint.singular_values-exact)) < 1e-11
    assert exact[0] <= (1+GAIN)**DEPTH+1e-12
    assert exact[-1] >= (1-GAIN)**DEPTH-1e-12
    norm = np.linalg.norm
    results = []
    for _ in range(3):
        target = rng.normal(size=width)
        target = torch.from_numpy(.025*target/norm(target))
        results.append(loss_curve(model, jacobian, target))
    return {"key": f"{family}:{width}:{seed}", "family": family, "width": width, "seed": seed,
            "depth": DEPTH, "gain": GAIN,
            "direction_gram": (model.input_directions @ model.input_directions.T).tolist(), "active_dimension": fingerprint.active_dimension,
            "jacobian_min_singular_value": float(exact[-1]),
            "jacobian_max_singular_value": float(exact[0]),
            "per_block_singular_values": [1+GAIN, *([1.]*(width-1))],
            "guaranteed_interval": [(1-GAIN)**DEPTH, (1+GAIN)**DEPTH],
            "max_spectrum_disagreement": float(np.max(np.abs(fingerprint.singular_values-exact))),
            "training": results}


def off_origin_check():
    rng = np.random.default_rng(71839)
    results = []
    for width in (8, 17):
        # Non-symmetric low-rank blocks and a nonzero probe exercise the
        # chain rule at the intermediate state of every block.
        model = Stack(axes(width, "random", rng), axes(width, "random", rng))
        for scale in (.02, 1., 5.):
            sample = torch.from_numpy(rng.normal(size=width)*scale)
            expected = torch.linalg.svdvals(torch.func.jacfwd(model)(sample)).numpy()
            measured = compose_fingerprint(model.interfaces(sample)).singular_values
            error = float(np.max(np.abs(expected-measured)))
            assert error < 1e-11
            results.append({"width": width, "state_scale": scale, "max_error": error})
    return results


def search_task(width, seed, kind, priors=None):
    rng = np.random.default_rng(seed)
    reference, _ = np.linalg.qr(rng.normal(size=(width, 4)))
    candidates = []
    for slot in range(4):
        candidates.append(("aligned", Stack(np.tile(reference[:, slot], (DEPTH, 1)))))
        for family in ("spread", "random"):
            candidates.append((family, Stack(axes(width, family, rng))))
    if kind == "focused":
        direction = reference[:, seed % 4]
    else:
        direction = rng.normal(size=width)
        direction -= reference @ (reference.T @ direction)
    direction /= np.linalg.norm(direction)
    calibration = [.025*(direction+.05*rng.normal(size=width)/np.sqrt(width)) for _ in range(2)]
    validation = [.025*(direction+.05*rng.normal(size=width)/np.sqrt(width)) for _ in range(2)]
    test = [.025*(direction+.12*rng.normal(size=width)/np.sqrt(width)) for _ in range(3)]
    zero = torch.zeros(width, dtype=torch.float64)
    fingerprints = [compose_fingerprint(model.interfaces(zero)) for _, model in candidates]
    budget, steps = 2, 1

    def score(index, targets):
        _, model = candidates[index]
        jacobian = torch.func.jacfwd(model)(zero)
        return float(np.mean([loss_curve(model, jacobian, torch.from_numpy(target), steps=steps)["observed"][-1]
                              for target in targets]))

    if priors is None:
        return [(kind, family, score(i, validation)) for i, (family, _) in enumerate(candidates)]
    shuffled = rng.permutation(len(candidates)).tolist()
    rank = {i: position for position, i in enumerate(shuffled)}
    forecasts = [float(np.mean([entry.fractional_residual(target, steps) for target in calibration]))
                 for entry in fingerprints]
    orders = {
        "random": shuffled,
        "motif_only": sorted(shuffled, key=lambda i: (priors[kind, candidates[i][0]], rank[i])),
        "spectral_only": sorted(shuffled, key=lambda i: round(float(fingerprints[i].singular_values[0]/
                                fingerprints[i].singular_values[-1]), 12)),
        "alignment_only": sorted(shuffled, key=lambda i: (forecasts[i], rank[i])),
        "task_and_alignment": sorted(shuffled, key=lambda i: (forecasts[i]+.01*priors[kind, candidates[i][0]], rank[i])),
    }
    # Each policy evaluates exactly two candidates on the same validation data.
    # This cache only avoids duplicate fits across policy arms.
    measured = {}
    result = {}
    for arm, order in orders.items():
        for candidate in order[:budget]:
            if candidate not in measured:
                measured[candidate] = score(candidate, validation)
        select = min(order[:budget], key=measured.__getitem__)
        result[arm] = {"candidates": order[:budget], "selected": select,
                       "test_loss_fraction": score(select, test)}
    return {"seed": seed, "task": kind, "arms": result}


def search_check():
    kinds = ("focused", "diffuse")
    observed = defaultdict(list)
    for seed in range(15090, 15094):
        for kind in kinds:
            for task, family, score in search_task(32, seed, kind):
                observed[task, family].append(score)
    priors = {key: float(np.mean(values)) for key, values in observed.items()}
    results = [search_task(96, seed, kind, priors) for seed in range(28041, 28049) for kind in kinds]
    aggregates = {
        kind: {
            arm: float(np.median([row["arms"][arm]["test_loss_fraction"] for row in results if row["task"] == kind]))
            for arm in results[0]["arms"]
        }
        for kind in kinds
    }
    return {"width": 96, "candidate_budget": 2, "short_fitting_steps": 1, "candidate_pool": 12,
            "source_priors": {f"{kind}:{family}": score for (kind, family), score in priors.items()},
            "summary": aggregates, "cases": results}


def time_median(fn, blocks, repeats=13):
    fn(blocks)
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        fn(blocks)
        samples.append(perf_counter_ns()-start)
    return int(np.median(samples))


def scaling_check():
    results = []
    rng = np.random.default_rng(54269)
    for width in (32, 96, 192, 384):
        blocks = Stack(axes(width, "random", rng)).interfaces(torch.zeros(width, dtype=torch.float64))
        result = compose_fingerprint(blocks)
        reference = dense_singular(blocks)
        assert np.allclose(result.singular_values, reference, rtol=1e-11, atol=1e-11)
        results.append({"width": width, "active_dimension": result.active_dimension,
                        "factor_elements": result.representation_elements,
                        "dense_product_elements": width*width,
                        "reduced_median_ns": time_median(compose_fingerprint, blocks),
                        "dense_median_ns": time_median(dense_singular, blocks)})
    return results


def gauge_check():
    identity = np.eye(3)
    left = identity[:, :1]*.125
    right = identity[:, 1:2]
    regular = compose_fingerprint([ResidualJacobian(left, right)])
    rescaled = compose_fingerprint([ResidualJacobian(left*1e-30, right*1e30)])
    assert regular.active_dimension == rescaled.active_dimension == 2
    assert np.allclose(regular.singular_values, rescaled.singular_values, atol=1e-12)
    singleton = compose_fingerprint([ResidualJacobian(np.zeros((3, 1)), np.zeros((3, 1)))])
    assert singleton.active_dimension == 0
    assert singleton.fractional_residual(identity[:, 0], 1) == 0.
    return float(np.max(np.abs(regular.singular_values-rescaled.singular_values)))


def evaluate():
    cases = [trial(width, family, 7293+i) for width in (32, 96)
             for family in FAMILIES for i in range(6)]
    grouped = defaultdict(list)
    for row in cases:
        grouped[row["family"]].append(row)
    summary = {}
    for family, rows in grouped.items():
        curves = [trial for row in rows for trial in row["training"]]
        summary[family] = {
            "cases": len(rows),
            "median_active_dimension": float(np.median([row["active_dimension"] for row in rows])),
            "median_sigma_max": float(np.median([row["jacobian_max_singular_value"] for row in rows])),
            "median_final_loss_fraction": float(np.median([curve["observed"][-1] for curve in curves])),
            "worst_learning_forecast_gap": max(curve["worst_absolute_gap"] for curve in curves),
        }
    assert summary["aligned"]["median_sigma_max"] > 7*summary["spread"]["median_sigma_max"]
    return {"format": "visuaml-pointwise-jacobian-sv-v1", "cases": cases, "summary": summary,
            "off_origin": off_origin_check(), "reciprocal_rescaling_error": gauge_check(), "scaling": scaling_check(), "task_search": search_check()}


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--write", action="store_true")
    actions.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    receipt = evaluate()
    if args.write:
        OUT.write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8", newline="\n")
    if args.reload:
        saved = json.loads(OUT.read_text(encoding="utf-8"))
        for data in (saved, receipt):
            for row in data["scaling"]:
                row.pop("reduced_median_ns")
                row.pop("dense_median_ns")
        assert saved == receipt
        print("Reproduced 48 local spectra, 144 training traces, off-origin checks, and 16 task search episodes.")
    print(json.dumps({"composition": receipt["summary"], "search": receipt["task_search"]["summary"]}, indent=2))


if __name__ == "__main__":
    main()
