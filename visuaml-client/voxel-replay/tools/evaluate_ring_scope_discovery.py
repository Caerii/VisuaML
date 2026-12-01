"""Use bounded local interventions to expand a frozen library of ring circuits."""
from argparse import ArgumentParser
from collections import Counter
from functools import partial
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

from demonstration_routing import excludes_zero
from evaluate_ring_context_routing import candidate_bank, learned_responses, target_components
from evaluate_ring_learning_components import CHANNELS, Examples, RUNS, Stream, learn, targets
from evaluate_motif_architecture_search import normalized, pair_geometry
from ring_attention import ring_components, ring_distance_difference

OUT = Path(__file__).resolve().parents[1] / "evidence" / "ring-scope-discovery.json"
EXPECTED_DISTANCES = {"two-scales": (1, 2), "opposite-gates": (1, 3),
                      "sparse-routing": (2, 4), "shared-only": (), "signed-routing": (1,)}
SCAN_DISTANCES = (1, 2, 3, 4, 5)
FAMILIES = ("two-scales", "opposite-gates", "sparse-routing")
NOISE = .08
INTERVENTIONS = 6
TRAIN_EXAMPLES = 48
STEPS = 100
ARMS = ("local", "dense", "discovered")


def audit_composed_reach():
    """A distant witness can arise through two short steps."""
    rng = np.random.default_rng(331209)

    def neighbor_average(x):
        return (np.roll(x, 1, axis=1) + np.roll(x, -1, axis=1)) / 2

    checked = 0
    for length in (7, 8, 13, 24):
        x = rng.integers(-32, 33, size=(16, length)).astype(np.float64) / 8
        changed = x.copy()
        changed[:, 2] += 4
        assert np.array_equal(neighbor_average(x)[:, 0], neighbor_average(changed)[:, 0])
        twice = neighbor_average(neighbor_average(x))
        direct = (np.roll(x, 2, axis=1) + 2 * x + np.roll(x, -2, axis=1)) / 4
        assert np.array_equal(twice, direct)
        change = neighbor_average(neighbor_average(changed))[:, 0] - twice[:, 0]
        assert np.array_equal(change, np.ones(len(x)))
        checked += len(x)
    return {"examples": checked, "one_layer_response_change": 0, "two_layer_response_change": 1,
            "two_step_equals_direct_stencil": True}


def audit_distance_kernel():
    """Check the sparse runtime against the original masked attention."""
    rng = torch.Generator().manual_seed(63345)
    max_error, timings = 0., []
    for length in (13, 24, 128, 512):
        position = torch.arange(length)
        separated = (position[:, None] - position).abs()
        support = (separated == 2) | (separated == length - 2)
        latent = torch.randn((4, length, 8), dtype=torch.float64, generator=rng, requires_grad=True)
        cotangent = torch.randn(latent.shape, dtype=torch.float64, generator=rng)
        for rule in ("softmax", "signed"):
            normalize = partial(normalized, rule)

            def dense():
                weights = normalize(pair_geometry("dot", latent), support)
                return ring_components(weights, latent)[1]

            def sparse():
                return ring_distance_difference(latent, 2, normalize)

            expected, result = dense(), sparse()
            expected_gradient = torch.autograd.grad((expected * cotangent).sum(), latent)[0]
            actual_gradient = torch.autograd.grad((result * cotangent).sum(), latent)[0]
            error = max((expected - result).abs().max().item(),
                        (expected_gradient - actual_gradient).abs().max().item())
            max_error = max(max_error, error)
            if length >= 24:
                with torch.no_grad():
                    dense(), sparse()
                    durations = [[], []]
                    for _ in range(9):
                        for run, samples in zip((dense, sparse), durations, strict=True):
                            start = perf_counter_ns()
                            for _ in range(4):
                                run()
                            samples.append((perf_counter_ns() - start) / 4)
                timings.append({"length": length, "rule": rule,
                                "dense_median_ns": median(durations[0]), "sparse_median_ns": median(durations[1])})
    assert max_error < 1e-12
    return max_error, timings


def teacher(family, x):
    if family not in ("opposite-gates", "sparse-routing"):
        return targets(family, x)
    a, b, c, _ = np.moveaxis(x, -1, 0)
    even = .5 * (np.roll(b, 1, axis=1) + np.roll(b, -1, axis=1))
    def difference(distance):
        return np.roll(b, distance, axis=1) - np.roll(b, -distance, axis=1)
    if family == "opposite-gates":
        return even + .45 * (np.tanh(c) * difference(1) - np.tanh(a - c) * difference(3))
    source_key = a * (1 + np.tanh(c))
    left = np.roll(b, 4, axis=1) * (1 / (1 + np.exp(-source_key * np.roll(c, 4, axis=1))))
    right = np.roll(b, -4, axis=1) * (1 / (1 + np.exp(-source_key * np.roll(c, -4, axis=1))))
    return even + .5 * (np.tanh(a) * difference(2) + left - right)


def odd_target(family, x):
    if family not in ("opposite-gates", "sparse-routing"):
        return target_components(family, x)[1]
    return (teacher(family, x) - teacher(family, x[:, ::-1])[:, ::-1]) / 2


def scan(family, shared, bank, rng):
    """Only observe a single aligned output while replacing a distant token."""
    effects = []
    for distance in SCAN_DISTANCES:
        source = rng.normal(size=(INTERVENTIONS, 13, CHANNELS))
        changed = source.copy()
        slot = np.where(np.arange(INTERVENTIONS) % 2, distance, -distance)
        changed[np.arange(INTERVENTIONS), slot] = rng.normal(size=(INTERVENTIONS, CHANNELS))
        _, base = learned_responses(shared, bank, source)
        _, replacement = learned_responses(shared, bank, changed)
        legacy_effect = np.max(np.abs(replacement[:, :, 0] - base[:, :, 0])).item()
        if distance > 1:
            assert legacy_effect == 0
        measured = [odd_target(family, x)[:, 0] + rng.uniform(-NOISE, NOISE, size=INTERVENTIONS)
                    for x in (source, changed)]
        contrast = measured[1] - measured[0]
        effects.append({"distance": distance, "contrasts": contrast.tolist(),
                        "legacy_max_abs_contrast": legacy_effect,
                        "witness": excludes_zero(contrast, 2 * NOISE)})
    support = tuple(row["distance"] for row in effects if row["witness"])
    return support, effects


class Corrections(nn.Module):
    """Add independent learned corrections to a locked directional response."""

    def __init__(self, specification, rule, seed):
        super().__init__()
        self.heads = nn.ModuleList(Stream("odd", rule, distance, seed + ix, bias=False, exact_distance=exact)
                                   for ix, (distance, exact) in enumerate(specification))

    def forward(self, x):
        return torch.stack([head(x) for head in self.heads], dim=0).sum(dim=0)


def split(family, shared, bank, rng, length, count):
    x = rng.normal(size=(count, length, CHANNELS))
    even, legacy = learned_responses(shared, bank, x)
    return torch.from_numpy(x), odd_target(family, x), teacher(family, x), even, legacy


@torch.no_grad()
def assess(prediction, data, route):
    x, odd, target, even, old = data
    correction = prediction(x).numpy() if prediction is not None else 0
    residual = old[route] + correction
    return {"odd_mse": float(np.mean(np.square(residual - odd))),
            "full_mse": float(np.mean(np.square(even + residual - target)))}


def fit_family(rule, seed, family, shared, bank, discovered, rng):
    training = split(family, shared, bank, rng, 13, TRAIN_EXAMPLES)
    validation = split(family, shared, bank, rng, 15, 48)
    test = split(family, shared, bank, rng, 24, 96)
    route = int(np.argmin(np.mean(np.square(training[4] - training[1]), axis=(1, 2))))
    base_validation = assess(None, validation, route)
    base_test = assess(None, test, route)
    modes = {}
    if discovered:
        outermost = max(discovered)
        modes = {"local": [(1, True)] * len(discovered), "dense": [(outermost, False)] * len(discovered),
                 "discovered": [(offset, True) for offset in discovered]}
    source_before = tuple(np.ascontiguousarray(array).view(np.uint64).copy()
                          for array in learned_responses(shared, bank, test[0].numpy()))
    results = {}
    for name, specification in modes.items():
        model = Corrections(specification, rule, seed + 6400)
        correction_target = torch.from_numpy(training[1] - training[4][route])
        learn(model, Examples(training[0], correction_target, -correction_target.flip(1)), STEPS, paired=False)
        candidate = assess(model, validation, route)
        accepted = candidate["odd_mse"] <= .98 * base_validation["odd_mse"]
        measured = assess(model, test, route)
        results[name] = {"validation": candidate, "test": measured, "accepted": accepted,
                         "used_test": measured if accepted else base_test,
                         "parameters": sum(p.numel() for p in model.parameters())}
    source_after = learned_responses(shared, bank, test[0].numpy())
    assert all(np.array_equal(old, np.ascontiguousarray(new).view(np.uint64))
               for old, new in zip(source_before, source_after, strict=True))
    assert len({row["parameters"] for row in results.values()}) <= 1
    return {"legacy_route": route, "legacy_validation": base_validation,
            "legacy_test": base_test, "new_routes": results, "legacy_outputs_preserved": True}


def evaluate():
    kernel_error, timings = audit_distance_kernel()
    rows = []
    for rule in ("softmax", "signed"):
        for seed in RUNS:
            shared, bank = candidate_bank(rule, seed)
            for index, (family, expected) in enumerate(EXPECTED_DISTANCES.items()):
                rng = np.random.default_rng(seed + 8000 + 50 * index)
                scope, witnesses = scan(family, shared, bank, rng)
                # Evaluation checks are separate from the rule used to select support.
                assert not (set(scope) - set(expected))
                row = {"family": family, "rule": rule, "seed": seed, "scope": list(scope), "witnesses": witnesses}
                if family in FAMILIES:
                    row.update(fit_family(rule, seed, family, shared, bank, scope, rng))
                rows.append(row)
    summary = {}
    for family, expected in EXPECTED_DISTANCES.items():
        group = [row for row in rows if row["family"] == family]
        summary[family] = {"matched_scope": sum(tuple(row["scope"]) == expected for row in group),
                           "scopes": dict(Counter(",".join(map(str, row["scope"])) for row in group)),
                           "runs": len(group)}
        if family in FAMILIES:
            for arm in ("legacy", *ARMS):
                selected = [row["new_routes"].get(arm) for row in group]
                errors = [child["used_test"] if child is not None else row["legacy_test"]
                          for child, row in zip(selected, group, strict=True)]
                summary[family][arm] = {
                    "accepted": sum(child is not None and child["accepted"] for child in selected),
                    "median_odd_mse": float(np.median([row["odd_mse"] for row in errors])),
                    "median_full_mse": float(np.median([row["full_mse"] for row in errors])),
                }
    return {"format": "visuaml-ring-scope-discovery-v1", "summary": summary, "runs": rows,
            "composed_reach": audit_composed_reach(),
            "distance_kernel_max_value_or_gradient_error": kernel_error, "timings": timings,
            "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                            "numpy": np.__version__, "threads": torch.get_num_threads()},
            "protocol": {"distances": list(SCAN_DISTANCES), "paired_interventions_per_distance": INTERVENTIONS,
                         "noise_per_aligned_response": NOISE, "steps": STEPS, "train": TRAIN_EXAMPLES,
                         "acceptance_validation_mse_ratio": .98}}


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
        saved = json.loads(OUT.read_text(encoding="utf-8"))
        assert {k: v for k, v in saved.items() if k != "timings"} == {
            k: v for k, v in report.items() if k != "timings"}
        print("Reproduced every scope witness, fit, and held-out comparison.")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
