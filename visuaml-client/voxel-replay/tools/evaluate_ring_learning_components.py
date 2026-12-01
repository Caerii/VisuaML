"""Train and transplant separate reflection components of circular attention."""
from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import platform

import numpy as np
import torch
from torch import nn

from evaluate_motif_architecture_search import normalized, pair_geometry
from ring_attention import align_reflection, ring_components, ring_distance_difference

OUT = Path(__file__).resolve().parents[1] / "evidence" / "ring-learning-components.json"
FAMILIES = ("gated-difference", "signed-routing", "two-scales", "shared-only")
MODES = {"symmetric": ("even", "even"), "signed-messages": ("mixed", "mixed"),
         "separate-components": ("even", "odd")}
RUNS = (53021, 53022, 53023, 53024)
LR = .20
STEPS = 120
ADAPT_STEPS = 72
TRAIN_EXAMPLES = 64
ADAPT_EXAMPLES = 16
CHANNELS = 4


@dataclass(frozen=True)
class Examples:
    x: torch.Tensor
    y: torch.Tensor
    reflected_y: torch.Tensor


def targets(family, x):
    """NumPy rules independent of the implementation used by the model."""
    a, b, c, _ = np.moveaxis(x, -1, 0)
    left, right = np.roll(b, 1, axis=1), np.roll(b, -1, axis=1)
    even = .5 * (left + right)
    if family == "gated-difference":
        odd = np.tanh(a) * (left - right) / 1.5
    elif family == "signed-routing":
        left_weight = 1 / (1 + np.exp(-a * np.roll(c, 1, axis=1)))
        right_weight = 1 / (1 + np.exp(-a * np.roll(c, -1, axis=1)))
        odd = left_weight * left - right_weight * right
    elif family == "two-scales":
        inner = (left - right) * np.tanh(a)
        outer = (np.roll(b, 2, axis=1) - np.roll(b, -2, axis=1)) * np.tanh(c)
        odd = .48 * (inner + outer)
    elif family == "shared-only":
        odd = np.zeros_like(even)
    else:
        raise ValueError(f"unknown target family: {family}")
    return even + odd


def examples(family, seed, count, length):
    x = np.random.default_rng(seed).normal(size=(count, length, CHANNELS))
    reflected = x[:, ::-1, :]
    return Examples(torch.from_numpy(x), torch.from_numpy(targets(family, x)),
                    torch.from_numpy(targets(family, reflected)))


class Stream(nn.Module):
    def __init__(self, mode, rule, radius, seed, *, bias, exact_distance=False):
        super().__init__()
        self.mode = mode
        self.rule = rule
        self.radius = radius
        self.exact_distance = exact_distance
        if exact_distance and mode != "odd":
            raise ValueError("exact distance is implemented for directional streams")
        self.encoder = nn.Linear(CHANNELS, 4, dtype=torch.float64)
        self.head = nn.Linear(12, 1, bias=bias, dtype=torch.float64)
        rng = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for layer in (self.encoder, self.head):
                layer.weight.normal_(0, .55 / layer.in_features**.5, generator=rng)
                if layer.bias is not None:
                    layer.bias.zero_()

    def forward(self, x):
        latent = self.encoder(x).tanh()
        if self.exact_distance:
            odd = ring_distance_difference(latent, self.radius,
                                           lambda scores, support: normalized(self.rule, scores, support))
        else:
            length = x.shape[1]
            token = torch.arange(length, device=x.device)
            distance = (token[:, None] - token).abs()
            # The pointwise input already has its own features.
            support = ((distance <= self.radius) | (distance >= length - self.radius)) & (distance != 0)
            weights = normalized(self.rule, pair_geometry("dot", latent), support)
            even, odd = ring_components(weights, latent)
        if self.mode == "odd":
            features = (odd, latent * odd, latent.square() * odd)
        else:
            aggregate = even if self.mode == "even" else (even + odd) / 2
            features = (latent, aggregate, latent * aggregate)
        return self.head(torch.cat(features, dim=-1)).squeeze(-1)


class RingLearner(nn.Module):
    def __init__(self, mode, rule, radius, seed):
        super().__init__()
        left, right = MODES[mode]
        self.first = Stream(left, rule, radius, seed, bias=True)
        self.second = Stream(right, rule, radius, seed + 1, bias=False)

    def forward(self, x):
        return self.first(x) + self.second(x)


def learn(model, data, steps, *, parameters=None, paired=True):
    if parameters is None:
        parameters = tuple(model.parameters())
    if paired:
        x = torch.cat((data.x, data.x.flip(1)))
        y = torch.cat((data.y, data.reflected_y))
    else:
        x, y = data.x, data.y
    for _ in range(steps):
        loss = (model(x) - y).square().mean()
        gradients = torch.autograd.grad(loss, parameters)
        with torch.no_grad():
            for parameter, gradient in zip(parameters, gradients, strict=True):
                parameter.add_(gradient, alpha=-LR)


@torch.no_grad()
def measure(model, data):
    prediction = model(data.x)
    aligned = model(data.x.flip(1)).flip(1)
    actual_even, actual_odd = align_reflection(prediction, aligned)
    target_even, target_odd = align_reflection(data.y, data.reflected_y.flip(1))
    even_error = (actual_even - target_even).square().mean().item()
    odd_error = (actual_odd - target_odd).square().mean().item()
    floor = target_odd.square().mean().item()
    rotation_error = (model(data.x.roll(1, dims=1)).roll(-1, dims=1) - prediction).abs().max().item()
    assert rotation_error < 1e-12
    assert np.isfinite(even_error + odd_error)
    return {"mse": even_error + odd_error, "even_mse": even_error, "odd_mse": odd_error,
            "reflection_floor": floor, "rotation_error": rotation_error}


def gradient_isolation(model, data):
    """Cross derivatives should vanish on paired examples, before or after learning."""
    x = data.x
    parameters = tuple(model.parameters())
    baseline = torch.cat((data.y, data.reflected_y))
    prediction = model(torch.cat((x, x.flip(1))))
    nudge = torch.tanh(x[..., 0])
    odd_shift = torch.cat((nudge, -nudge.flip(1)))
    even_shift = torch.cat((nudge, nudge.flip(1)))
    original = torch.autograd.grad((prediction - baseline).square().mean(), parameters, retain_graph=True)
    changed_odd = torch.autograd.grad((prediction - baseline - odd_shift).square().mean(),
                                     parameters, retain_graph=True)
    changed_even = torch.autograd.grad((prediction - baseline - even_shift).square().mean(), parameters)
    split = len(list(model.first.parameters()))
    even_change = max((a - b).abs().max().item() for a, b in zip(original[:split], changed_odd[:split], strict=True))
    odd_change = max((a - b).abs().max().item() for a, b in zip(original[split:], changed_even[split:], strict=True))
    assert max(even_change, odd_change) < 1e-12
    return {"even_gradient_change_from_odd_target": even_change, "odd_gradient_change_from_even_target": odd_change}


def audit_ring_components():
    rng = torch.Generator().manual_seed(39021)
    max_error = 0.
    for length in (2, 3, 4, 7, 8, 23):
        weights = torch.randn((2, length, length), generator=rng, dtype=torch.float64)
        values = torch.randn((2, length, 3), generator=rng, dtype=torch.float64)
        even, odd = ring_components(weights, values)
        scalar = torch.zeros_like(odd)
        for i in range(length):
            for j in range(length):
                delta = (i - j) % length
                sign = int(0 < delta and 2 * delta < length) - int(2 * delta > length)
                scalar[:, i] += sign * weights[:, i, j, None] * values[:, j]
        mirror_even, mirror_odd = ring_components(weights.flip((-2, -1)), values.flip(1))
        error = max((odd - scalar).abs().max().item(), (mirror_even.flip(1) - even).abs().max().item(),
                    (mirror_odd.flip(1) + odd).abs().max().item())
        max_error = max(max_error, error)
    assert max_error < 1e-12
    return max_error


def run_fresh():
    cases = []
    for family in FAMILIES:
        radius = 2 if family == "two-scales" else 1
        for rule in ("softmax", "signed"):
            for seed in RUNS:
                train = examples(family, seed, TRAIN_EXAMPLES, 9)
                test = examples(family, seed + 500, 96, 9)
                wider = examples(family, seed + 800, 96, 24)
                for mode in MODES:
                    learner = RingLearner(mode, rule, radius, seed)
                    assert sum(p.numel() for p in learner.parameters()) == 65
                    learn(learner, train, STEPS)
                    same, long = measure(learner, test), measure(learner, wider)
                    if mode == "symmetric":
                        assert abs(long["odd_mse"] - long["reflection_floor"]) < 1e-12
                    cases.append({"family": family, "rule": rule, "mode": mode, "seed": seed,
                                  "width_9": same, "width_24": long})
    return cases


def run_continual():
    cases = []
    for rule in ("softmax", "signed"):
        for seed in RUNS:
            base = RingLearner("separate-components", rule, 1, seed)
            source = examples("shared-only", seed + 1200, TRAIN_EXAMPLES, 7)
            source_test = examples("shared-only", seed + 1500, 96, 24)
            # Only the reusable reflection-even stream is pretrained. The odd stream keeps its seed.
            learn(base.first, source, STEPS)
            for family in ("gated-difference", "signed-routing"):
                adaptation = examples(family, seed + 1800, ADAPT_EXAMPLES, 11)
                target_test = examples(family, seed + 2100, 96, 24)
                gradient = gradient_isolation(base, adaptation)
                for mode in ("before", "protected", "joint"):
                    model = deepcopy(base)
                    if mode == "protected":
                        learn(model, adaptation, ADAPT_STEPS, parameters=tuple(model.second.parameters()), paired=False)
                    if mode == "joint":
                        learn(model, adaptation, ADAPT_STEPS, paired=False)
                    with torch.no_grad():
                        before = base.first(source_test.x)
                        after = model.first(source_test.x)
                        drift = (before - after).square().mean().item()
                        if mode == "protected":
                            assert torch.equal(before.view(torch.int64), after.view(torch.int64))
                        parity = max(
                            (model.first(target_test.x.flip(1)).flip(1) - model.first(target_test.x)).abs().max().item(),
                            (model.second(target_test.x.flip(1)).flip(1) + model.second(target_test.x)).abs().max().item(),
                        )
                        assert parity < 1e-12
                    cases.append({"family": family, "rule": rule, "seed": seed, "mode": mode,
                                  "source_even_drift": drift, "source": measure(model, source_test),
                                  "target": measure(model, target_test), "gradient": gradient})
    return cases


def main():
    parser = ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--reload", action="store_true")
    opts = parser.parse_args()
    torch.set_num_threads(1)
    report = {"format": "visuaml-ring-learning-components-v1",
              "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                              "numpy": np.__version__, "threads": torch.get_num_threads()},
              "configuration": {"steps": STEPS, "lr": LR, "train_examples": TRAIN_EXAMPLES,
                                "adapt_examples": ADAPT_EXAMPLES, "adapt_steps": ADAPT_STEPS},
              "primitive_max_error": audit_ring_components(), "fresh": run_fresh(), "continual": run_continual()}
    if opts.write:
        OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if opts.reload:
        assert json.loads(OUT.read_text(encoding="utf-8")) == report
        print("Reproduced the full receipt.")
    for family in FAMILIES:
        print(family, {mode: round(float(np.median([
            row["width_24"]["mse"] for row in report["fresh"] if row["family"] == family and row["mode"] == mode
        ])), 6) for mode in MODES})
    for mode in ("before", "protected", "joint"):
        rows = [row for row in report["continual"] if row["mode"] == mode]
        print(mode, {name: round(float(value), 8) for name, value in {
            "source_drift": np.median([row["source_even_drift"] for row in rows]),
            "target_loss": np.median([row["target"]["mse"] for row in rows]),
            "target_odd": np.median([row["target"]["odd_mse"] for row in rows]),
        }.items()})


if __name__ == "__main__":
    main()
