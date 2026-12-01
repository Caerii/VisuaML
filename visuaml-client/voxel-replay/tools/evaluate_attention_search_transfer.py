"""Matched-budget transfer of measured attention motifs to unseen task families."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, jacrev

from evaluate_motif_architecture_search import (
    Architecture, architecture_from_record, normalized, operations, pair_geometry,
    token_support, transform,
)
from motif_index import MotifIndex, MotifRecord

OUT = Path(__file__).resolve().parents[1] / "evidence" / "attention-search-transfer.json"
ARCHITECTURES = tuple(Architecture("dot", support, rule, message) for support, rule, message in product(
    ("dense", "causal", "cycle"), ("softmax", "signed"), ("raw", "channel_roll", "channel_cross")))
SOURCE = ("prefix-mean", "ring-product", "global-route", "prefix-signed")
HOLDOUT = ("prefix-gated", "ring-difference", "global-mixture", "ring-prefix")
SIGNATURE = ("f64[examples,tokens,channels]", "->", "f64[examples,tokens]")
BUDGET = 3
STEPS = 48
LR = .25
CALIBRATION = 6
SPECTRAL_STEPS = 8


@dataclass(frozen=True)
class Task:
    name: str
    family: str
    seed: int
    train: tuple
    validation: tuple
    test: tuple


def target(family, raw):
    """Independent target rules with no learned architecture calls."""
    a, b, c = np.moveaxis(raw[..., :3], -1, 0)
    count = a.shape[1]
    prefix = np.cumsum(b, axis=1) / np.arange(1, count + 1)
    neighbors = (np.roll(b, 1, axis=1) + np.roll(b, -1, axis=1)) / 2
    # Each query uses a global content score. This is distinct from fixed position.
    logits = 2.5 * a[:, :, None] * c[:, None, :]
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    routed = (weights @ b[:, :, None])[..., 0]
    if family == "prefix-mean":
        return prefix
    if family == "ring-product":
        return a * neighbors
    if family == "global-route":
        return routed
    if family == "prefix-signed":
        return np.tanh(a) * np.cumsum(b * np.tanh(c), axis=1) / np.arange(1, count + 1)
    if family == "prefix-gated":
        return prefix * (1 + np.tanh(2 * a)) + .2 * np.roll(b, 1, axis=1) * (np.arange(count) > 0)
    if family == "ring-difference":
        return (np.roll(b, 1, axis=1) - np.roll(b, -1, axis=1)) * np.tanh(a) + .5 * neighbors
    if family == "global-mixture":
        return .7 * routed + .3 * (a * b + b.mean(axis=1, keepdims=True))
    if family == "ring-prefix":
        return .65 * neighbors + .35 * np.tanh(a) * prefix
    raise ValueError(f"Unknown task family {family}")


def make_task(family, seed, *, holdout):
    rng = np.random.default_rng(seed)
    tokens, channels = (9, 5) if holdout else (7, 4)
    raw = rng.normal(size=(112, tokens, channels))
    y = target(family, raw)
    # All three partitions use training-only normalization.
    y = (y - y[:48].mean()) / y[:48].std()
    x = torch.from_numpy(raw)
    y = torch.from_numpy(y)
    return Task(f"{family}/{seed}", family, seed, (x[:48], y[:48]), (x[48:80], y[48:80]),
                (x[80:], y[80:]))


class LearnedAttention(nn.Module):
    def __init__(self, architecture, channels, seed, *, oriented=False):
        super().__init__()
        self.arch = architecture
        self.oriented = oriented
        self.encoder = nn.Linear(channels, 8, dtype=torch.float64)
        self.head = nn.Linear(24, 1, dtype=torch.float64)
        rng = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for layer in (self.encoder, self.head):
                layer.weight.normal_(0, .5 / layer.in_features**.5, generator=rng)
                layer.bias.zero_()

    def forward(self, x):
        latent = self.encoder(x).tanh()
        scores = pair_geometry(self.arch.geometry, latent)
        support = token_support(self.arch.support, x.shape[1])
        weights = normalized(self.arch.normalization, scores, support)
        if self.oriented:
            length = x.shape[1]
            position = torch.arange(length)
            displacement = (position[:, None] - position) % length
            weights = weights * (1 - 2 * (displacement == length - 1))
        aggregate = weights @ transform(self.arch.message, latent)
        return self.head(torch.cat((latent, aggregate, latent * aggregate), dim=-1)).squeeze(-1)


def mse(model, split):
    x, y = split
    return (model(x) - y).square().mean()


def train(task, arch, *, oriented=False):
    model = LearnedAttention(arch, task.train[0].shape[-1], task.seed, oriented=oriented)
    start = perf_counter_ns()
    for _ in range(STEPS):
        loss = mse(model, task.train)
        gradients = torch.autograd.grad(loss, tuple(model.parameters()))
        with torch.no_grad():
            for parameter, gradient in zip(model.parameters(), gradients, strict=True):
                parameter.add_(gradient, alpha=-LR)
    with torch.no_grad():
        result = {"validation": float(mse(model, task.validation)), "test": float(mse(model, task.test)),
                  "ns": perf_counter_ns() - start}
        if arch.support == "cycle" and task.family in ("ring-difference", "ring-prefix"):
            result["reflection"] = reflection_audit(model, task)
        return result


def reflection_audit(model, task):
    """Pair each example with its reflection and isolate the odd target energy."""
    x, y = task.test
    reflected = x.flip(1).contiguous()
    # Evaluate the original rule on the transformed input, using the original normalization.
    training_y = target(task.family, task.train[0].numpy())
    reflected_y = (target(task.family, reflected.numpy()) - training_y.mean()) / training_y.std()
    aligned_y = torch.from_numpy(reflected_y).flip(1)
    output, aligned = model(x), model(reflected).flip(1)
    rotation_error = float((model(x.roll(1, dims=1)).roll(-1, dims=1) - output).abs().max())
    assert rotation_error < 1e-12
    odd_error = ((output - aligned - y + aligned_y) / 2).square().mean()
    even_error = ((output + aligned - y - aligned_y) / 2).square().mean()
    odd_floor = ((y - aligned_y) / 2).square().mean()
    paired = ((output - y).square() + (aligned - aligned_y).square()).mean() / 2
    assert torch.allclose(paired, even_error + odd_error, rtol=1e-12, atol=1e-12)
    reflection_gap = float((output - aligned).abs().max())
    if not model.oriented:
        assert reflection_gap < 1e-12 and torch.allclose(odd_error, odd_floor, rtol=1e-12, atol=1e-12)
    return {"paired_mse": float(paired), "odd_target_energy": float(odd_floor), "odd_mse": float(odd_error),
            "even_mse": float(even_error), "reflection_equivariance_error": reflection_gap,
            "rotation_equivariance_error": rotation_error}


def task_descriptor(calibration):
    """Probe task targets for averaged context and pairwise interactions."""
    x, y = (tensor.numpy() for tensor in calibration)
    x = x[..., :3]
    y = y.ravel() - y.mean()
    length = x.shape[1]
    pooled = (
        x,
        np.cumsum(x, axis=1) / np.arange(1, length + 1)[None, :, None],
        (np.roll(x, 1, axis=1) + np.roll(x, -1, axis=1)) / 2,
        np.broadcast_to(x.mean(axis=1, keepdims=True), x.shape),
    )
    descriptor = []
    for context in pooled:
        features = np.concatenate((context, (x[..., None] * context[..., None, :]).reshape(*x.shape[:2], 9)),
                                  axis=-1).reshape(-1, 12)
        features -= features.mean(axis=0)
        descriptor.extend(y @ features / np.maximum(np.linalg.norm(features, axis=0) * np.linalg.norm(y), 1e-12))
    return np.asarray(descriptor)


def score_spectral(task, arch):
    """Frozen tangent forecast of calibration loss under the actual SGD step size."""
    x, y = (tensor[:CALIBRATION] for tensor in task.train)
    model = LearnedAttention(arch, x.shape[-1], task.seed)
    params = dict(model.named_parameters())

    def predict(weights):
        return functional_call(model, weights, (x,)).reshape(-1)

    with torch.no_grad():
        residual = predict(params) - y.ravel()
    blocks = jacrev(predict)(params)
    jacobian = torch.cat(tuple(block.reshape(len(residual), -1) for block in blocks.values()), dim=1).detach()
    kernel = jacobian @ jacobian.T / len(residual)
    spectrum, vectors = torch.linalg.eigh(kernel)
    rates = 1 - 2 * LR * spectrum
    forecast = vectors.T @ residual
    first_step = kernel @ residual
    assert torch.allclose(vectors @ (spectrum * forecast), first_step, rtol=1e-9, atol=1e-11)
    fraction = ((forecast * rates**SPECTRAL_STEPS).square().sum() / residual.square().sum()).item()
    return {"fraction": fraction, "largest_eigenvalue": spectrum[-1].item(),
            "effective_rank": (spectrum.sum().square() / spectrum.square().sum()).item()}


def score_gradient(task, arch):
    """Relative first-order loss forecast with one reverse pass per candidate."""
    calibration = tuple(tensor[:CALIBRATION] for tensor in task.train)
    model = LearnedAttention(arch, calibration[0].shape[-1], task.seed)
    loss = mse(model, calibration)
    gradient = torch.autograd.grad(loss, tuple(model.parameters()))
    return 1 - LR * sum(block.square().sum().item() for block in gradient) / loss.item()


def ranks(scores):
    result = np.empty(len(scores))
    result[np.argsort(scores, kind="stable")] = np.arange(len(scores)) / (len(scores) - 1)
    return result


def source_snapshot():
    rows, data = [], {}
    for family_id, family in enumerate(SOURCE):
        for run in range(2):
            task = make_task(family, 78120 + family_id * 100 + run, holdout=False)
            losses = [train(task, arch)["validation"] for arch in ARCHITECTURES]
            descriptor = task_descriptor(tuple(tensor[:CALIBRATION] for tensor in task.train))
            data[task.name] = {"descriptor": descriptor.tolist(), "validation": losses}
            for arch in ARCHITECTURES:
                rows.append(MotifRecord(f"{task.name}/{arch.key}", "trained-attention", SIGNATURE,
                                        operations(arch), (task.name, family), "source/" + task.name))
    return MotifIndex(rows), data


def rank_motifs(task, index, source):
    descriptor = task_descriptor(tuple(tensor[:CALIBRATION] for tensor in task.train))
    # Weight similarities on a fixed scale. Every source contributes and the prior is frozen.
    weights = np.array([np.exp(-np.linalg.norm(descriptor - row["descriptor"])**2 / .25)
                        for row in source.values()])
    weights /= weights.sum()
    prior = {arch: 0. for arch in ARCHITECTURES}
    for weight, (name, row) in zip(weights, source.items(), strict=True):
        rank = dict(zip(ARCHITECTURES, ranks(row["validation"]), strict=True))
        records = index.find(signature=SIGNATURE, family="trained-attention", tags=(name,))
        assert {architecture_from_record(record) for record in records} == set(ARCHITECTURES)
        for record in records:
            arch = architecture_from_record(record)
            prior[arch] += weight * rank[arch]
    return np.array([prior[arch] for arch in ARCHITECTURES]), dict(zip(source, weights.tolist(), strict=True))


def evaluate_task(task, index, source):
    start = perf_counter_ns()
    prior, weights = rank_motifs(task, index, source)
    motif_ns = perf_counter_ns() - start
    start = perf_counter_ns()
    spectral = [score_spectral(task, arch) for arch in ARCHITECTURES]
    spectral_ns = perf_counter_ns() - start
    start = perf_counter_ns()
    gradient = [score_gradient(task, arch) for arch in ARCHITECTURES]
    gradient_ns = perf_counter_ns() - start
    spectral_rank = ranks([row["fraction"] for row in spectral])
    motif_rank = ranks(prior)
    random_order = np.random.default_rng(task.seed + 8891).permutation(len(ARCHITECTURES))
    rankings = {
        "random": random_order,
        "motif": np.argsort(motif_rank, kind="stable"),
        "gradient": np.argsort(gradient, kind="stable"),
        "spectral": np.argsort(spectral_rank, kind="stable"),
        "combined": np.argsort((motif_rank + spectral_rank) / 2, kind="stable"),
        "exhaustive": np.arange(len(ARCHITECTURES)),
    }
    # All rankings are frozen before any held-out architecture is fitted.
    # Evaluate the full table once, then replay exactly the choices of each budgeted policy.
    fits = [train(task, arch) for arch in ARCHITECTURES]
    assert np.isfinite([row["validation"] for row in fits]).all()
    assert np.isfinite([row["test"] for row in fits]).all()
    assert np.isfinite([row["fraction"] for row in spectral]).all() and np.isfinite(gradient).all()
    policies = {}
    for name, order in rankings.items():
        shortlist = order if name == "exhaustive" else order[:BUDGET]
        selected = min(shortlist, key=lambda i: (fits[i]["validation"], i))
        policies[name] = {"shortlist": shortlist.tolist(), "selected": int(selected),
                          "validation": fits[selected]["validation"], "test": fits[selected]["test"]}
    orientation = {}
    for arch, fit in zip(ARCHITECTURES, fits, strict=True):
        if "reflection" in fit:
            oriented = train(task, arch, oriented=True)
            orientation[arch.key] = {"symmetric": fit["reflection"], "oriented": oriented["reflection"]}
    fit_ns = np.array([fit["ns"] for fit in fits])
    spectral_budget = spectral_ns + sum(fit_ns[rankings["spectral"][:BUDGET]])
    affordable = np.searchsorted(np.cumsum(fit_ns[random_order]), spectral_budget, side="right")
    matched = random_order[:affordable]
    random_at_spectral_cost = min(matched, key=lambda i: (fits[i]["validation"], i)) if len(matched) else None
    preprocessing = {"random": 0, "motif": motif_ns, "spectral": spectral_ns,
                     "gradient": gradient_ns, "combined": motif_ns + spectral_ns, "exhaustive": 0}
    policy_ns = {name: preprocessing[name] + int(sum(fit_ns[row["shortlist"]]))
                 for name, row in policies.items()}
    return {"task": task.name, "family": task.family, "seed": task.seed,
            "source_weights": weights, "spectra": spectral, "gradient_forecast": gradient,
            "motif_prior": prior.tolist(),
            "fits": [{key: val for key, val in fit.items() if key in ("validation", "test")} for fit in fits],
            "policies": policies, "orientation_audit": orientation,
            "timing_ns": {"motif": motif_ns, "spectral": spectral_ns, "gradient": gradient_ns,
                          "candidate_fits": fit_ns.tolist(),
                          "policy": policy_ns, "random_at_spectral_cost": {
                              "affordable_fits": len(matched),
                              "test": None if random_at_spectral_cost is None else fits[random_at_spectral_cost]["test"]}}}


def evaluate():
    start = perf_counter_ns()
    index, source = source_snapshot()
    source_ns = perf_counter_ns() - start
    assert {key.split("/")[0] for key in source}.isdisjoint(HOLDOUT)
    # Exclude one-time autodiff setup from per-task method costs.
    warmup = make_task(SOURCE[0], 10991, holdout=False)
    score_spectral(warmup, ARCHITECTURES[0])
    score_gradient(warmup, ARCHITECTURES[0])
    holdout = [evaluate_task(make_task(family, 42810 + family_id * 100 + run, holdout=True), index, source)
               for family_id, family in enumerate(HOLDOUT) for run in range(3)]
    assert Counter(row["family"] for row in holdout) == dict.fromkeys(HOLDOUT, 3)
    names = tuple(holdout[0]["policies"])
    summary = {}
    for name in names:
        rows = [trial["policies"][name] for trial in holdout]
        budget = len(ARCHITECTURES) if name == "exhaustive" else BUDGET
        assert all(len(row["shortlist"]) == len(set(row["shortlist"])) == budget for row in rows)
        summary[name] = {
            "training_trials_per_task": budget,
            "median_test_mse": float(np.median([row["test"] for row in rows])),
            "median_test_by_family": {family: float(np.median([
                trial["policies"][name]["test"] for trial in holdout if trial["family"] == family]))
                for family in HOLDOUT},
            "found_exhaustive_selection": sum(trial["policies"][name]["selected"] ==
                                              trial["policies"]["exhaustive"]["selected"] for trial in holdout),
            "wins_vs_random": sum(trial["policies"][name]["test"] < trial["policies"]["random"]["test"]
                                  for trial in holdout),
            "losses_vs_random": sum(trial["policies"][name]["test"] > trial["policies"]["random"]["test"]
                                    for trial in holdout),
        }
    return {"format": "visuaml-attention-search-transfer-v1", "source_index_sha256": index.fingerprint(),
            "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                            "numpy": np.__version__, "threads": torch.get_num_threads()},
            "architectures": [arch.key for arch in ARCHITECTURES],
            "budget": {"trials": BUDGET, "steps": STEPS, "lr": LR, "calibration_examples": CALIBRATION,
                       "kernel_forecast_steps": SPECTRAL_STEPS, "train": 48, "validation": 32, "test": 32},
            "source": source, "holdout": holdout, "summary": summary, "timing_ns": {"source_build": source_ns}}


def without_timings(report):
    return {key: ([{k: v for k, v in row.items() if k != "timing_ns"} for row in value]
                  if key == "holdout" else value) for key, value in report.items() if key != "timing_ns"}


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = evaluate()
    if args.write:
        OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if args.reload:
        saved = json.loads(OUT.read_text(encoding="utf-8"))
        assert without_timings(report) == without_timings(saved)
        print("Reproduced every source score, held-out ranking and fit.")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
