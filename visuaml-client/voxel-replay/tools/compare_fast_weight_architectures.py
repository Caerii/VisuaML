
"""Measure the cost and effect of learning separated memory addresses."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from train_tiny_fast_weights import BATCH, KINDS, Memory, STEPS, sample, score


ARMS = (*KINDS, "hybrid", "gated_delta_separated")
SEEDS = (3541, 6613, 8273)
WALL_BUDGET = 0.5
GEOMETRY_WEIGHT = 0.25


class Hybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Memory("attention")
        self.delta = Memory("gated_delta")
        self.mix = nn.Parameter(torch.zeros(()))

    def forward(self, *features):
        attention, delta = self.attention(*features), self.delta(*features)
        weight = self.mix.sigmoid()
        return weight * attention + (1 - weight) * delta


def architecture(name):
    if name == "hybrid":
        return Hybrid()
    return Memory("gated_delta" if name == "gated_delta_separated" else name)


@torch.no_grad()
def address_metrics(model):
    if isinstance(model, Hybrid):
        return {"attention": address_metrics(model.attention), "gated_delta": address_metrics(model.delta)}
    addresses = F.normalize(model.address.weight, dim=-1)
    probes = addresses @ addresses.T
    cov = probes[~torch.eye(len(probes), dtype=torch.bool)]
    edit_cost = []
    normalized = addresses.to(torch.float64)
    # Reset the generator, so each arm sees the same target and guard IDs.
    selection = torch.Generator().manual_seed(47813)
    for _ in range(32):
        chosen = torch.randperm(len(addresses), generator=selection)[:9]
        wanted, guards = normalized[chosen[0]], normalized[chosen[1:]]
        _, singular, directions = torch.linalg.svd(guards, full_matrices=False)
        protected = directions[singular > singular[0] * 1e-8]
        residual = wanted - (wanted @ protected.T) @ protected
        free = float(residual.norm())
        if free > 1e-8:
            edit_cost.append(1 / free)
    return {
        "max_abs_overlap": float(cov.abs().max()), "rms_overlap": float(cov.square().mean().sqrt()),
        "guarded_unit_edit_median_norm": float(torch.tensor(edit_cost).median()) if edit_cost else None,
        "guarded_unit_edit_feasible": len(edit_cost), "guarded_unit_edit_probes": 32,
    }


def train(name, seed, examples, held, wall_budget):
    torch.manual_seed(seed)
    model = architecture(name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    initial = address_metrics(model)
    checkpoint_io_seconds = 0.0
    # Precompute warm-up without consuming optimizer state or data exposure.
    *features, expected = examples[0]
    F.cross_entropy(model(*features), expected).backward()
    optimizer.zero_grad(set_to_none=True)

    elapsed, seen = 0.0, 0
    budget_state = {key: value.clone() for key, value in model.state_dict().items()}
    first = None
    for step in range(len(examples)):
        *features, expected = examples[step]
        start = perf_counter()
        loss = F.cross_entropy(model(*features), expected)
        if name == "gated_delta_separated":
            normalized = F.normalize(model.address.weight, dim=-1)
            # The diagonal is fixed by normalization, so its gradient is zero.
            loss = loss + GEOMETRY_WEIGHT * (normalized @ normalized.T).square().mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        elapsed += perf_counter() - start
        if elapsed <= wall_budget:
            snapshot_start = perf_counter()
            candidate = {key: value.clone() for key, value in model.state_dict().items()}
            snapshot_time = perf_counter() - snapshot_start
            checkpoint_io_seconds += snapshot_time
            if elapsed + checkpoint_io_seconds <= wall_budget:
                seen = step + 1
                budget_state = candidate
        if step + 1 == STEPS:
            first = {
                "seconds": elapsed, "steps": step + 1, "geometry": address_metrics(model),
                "evaluation": {length: score(model, items) for length, items in held.items()},
            }
            if elapsed + checkpoint_io_seconds > wall_budget:
                break
        if step + 1 > STEPS and elapsed + checkpoint_io_seconds > wall_budget:
            break
    model.load_state_dict(budget_state)
    return {
        "arm": name, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
        "initial_geometry": initial, "equal_exposure": first,
        "wall_budget": {
            "steps": seen, "budget_seconds": wall_budget, "snapshot_seconds": checkpoint_io_seconds,
            "geometry": address_metrics(model),
            "evaluation": {length: score(model, items) for length, items in held.items()},
        },
    }


def run(wall_budget):
    torch.set_num_threads(1)
    rows = []
    for index, seed in enumerate(SEEDS):
        train_generator = torch.Generator().manual_seed(seed)
        eval_generator = torch.Generator().manual_seed(seed + 10_000)
        examples = [sample(train_generator, 8 if i % 2 else 12, BATCH) for i in range(STEPS * 8)]
        held = {n: [sample(eval_generator, n, BATCH) for _ in range(16)] for n in (8, 24, 48)}
        for name in ARMS[index:] + ARMS[:index]:
            rows.append(train(name, seed, examples, held, wall_budget))
            print(name, seed, flush=True)
    return {
        "torch": torch.__version__, "device": "cpu", "threads": 1,
        "batch": BATCH, "geometry_weight": GEOMETRY_WEIGHT,
        "time_meter": "Optimizer steps and saving recoverable parameters. Shared example creation, warm-up and independent scoring are outside the training budget.",
        "results": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wall-budget", type=float, default=WALL_BUDGET)
    args = parser.parse_args()
    if args.wall_budget <= 0:
        parser.error("--wall-budget must be positive")
    args.output.write_text(json.dumps(run(args.wall_budget), indent=2, allow_nan=False) + "\n", encoding="utf8")
