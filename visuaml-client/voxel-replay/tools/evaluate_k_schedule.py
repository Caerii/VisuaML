"""Compare immediate-default training and dispatch at equal wall and update budgets."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from computational_motifs import BASE, COMPOSITIONS, identify, predictions
from evaluate_j_search import digest, write
from evaluate_k_catalogue import events_in_blocks
from evaluate_k_memory import accuracy, fit, search, target

TASKS = ("first", "last", "conditional_sum", "recent_max", "mixed", "unknown")
SEEDS = (91601, 91621, 91631, 91639)
POLICIES = ("fixed", "search", "probe_first", "default_first")
PORTFOLIO = {
    "first": BASE["first"],
    "last": BASE["last"],
    "conditional_sum": COMPOSITIONS["conditional_sum"],
    "recent_max": COMPOSITIONS["recent_max"],
}


def deploy(policy, seed, train, yt, dev, yd, unit, budget):
    start = perf_counter()
    end = start + budget if unit == "wall_seconds" else start + 3
    count = None if unit == "wall_seconds" else budget
    prefix_cost = 0
    if policy == "search" and unit == "wall_seconds":
        chosen, model, steps, _ = search(
            seed, train, yt, dev, yd, [None, *PORTFOLIO], start, budget
        )
        return chosen, model, steps, None, perf_counter() - start
    if policy == "search":
        screened = {}
        for candidate in (None, *PORTFOLIO):
            model, advance, checkpoint = fit(seed, train, yt, candidate, end, 3)
            screened[candidate] = (
                accuracy(model, dev, yd, candidate),
                advance,
                checkpoint,
            )
        chosen = max(screened, key=lambda k: screened[k][0])
        _, advance, checkpoint = screened[chosen]
        prefix_cost = 3 * (len(screened) - 1)
        advance(end, count - prefix_cost)
    else:
        decision = None
        if policy in ("fixed", "default_first"):
            _, advance, checkpoint = fit(seed, train, yt, None, end, 6)
        if policy in ("default_first", "probe_first"):
            decision = identify(predictions(PORTFOLIO, dev), yd)
        chosen = decision.motif if decision else None
        if policy == "probe_first" or chosen is not None:
            if policy == "default_first":
                prefix_cost = advance(0)
            _, advance, checkpoint = fit(seed, train, yt, chosen, end, 0)
        limit = None if count is None else count - prefix_cost
        advance(end - 0.002, limit)
    model, steps = checkpoint(end)
    return chosen, model, steps, prefix_cost, perf_counter() - start


def run(spec):
    rows = []
    for seed in spec["seeds"]:
        for i, rule in enumerate(spec["tasks"]):
            train = events_in_blocks(seed + i * 139, 320, 8)
            dev = events_in_blocks(seed + i * 139 + 1, 48, 8)
            yt, yd = target(rule, train), target(rule, dev)
            choices = []
            for unit, budget in spec["budgets"]:
                for policy in np.random.default_rng(seed + i).permutation(POLICIES):
                    selected, model, steps, discarded, seconds = deploy(
                        policy, seed, train, yt, dev, yd, unit, budget
                    )
                    choices.append(
                        (
                            unit,
                            budget,
                            policy,
                            selected,
                            model,
                            steps,
                            discarded,
                            seconds,
                        )
                    )
            held = events_in_blocks(seed + i * 139 + 900000, 192, 10)
            labels = target(rule, held)
            for (
                unit,
                budget,
                policy,
                selected,
                model,
                steps,
                discarded,
                seconds,
            ) in choices:
                rows.append(
                    {
                        "seed": seed,
                        "task": rule,
                        "unit": unit,
                        "budget": budget,
                        "policy": policy,
                        "selected": selected,
                        "accuracy": accuracy(model, held, labels, selected),
                        "seconds": seconds,
                        "steps": steps,
                        "discarded_steps": discarded,
                    }
                )
    return rows


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    plan = args.directory / "frozen.json"
    if plan.exists():
        raise FileExistsError(plan)
    torch.set_num_threads(1)
    torch.optim.AdamW(torch.nn.Linear(1, 1).parameters())
    spec = {
        "code": digest(Path(__file__)),
        "seeds": SEEDS,
        "tasks": TASKS,
        "budgets": [("wall_seconds", 0.065), ("wall_seconds", 0.135), ("updates", 64)],
        "policies": POLICIES,
    }
    write(plan, spec)
    write(
        args.directory / "results.json", {"frozen_sha": digest(plan), "rows": run(spec)}
    )
