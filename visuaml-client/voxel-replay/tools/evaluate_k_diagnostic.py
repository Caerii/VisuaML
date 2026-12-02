"""Test sequential hypothesis checks and detect a redefinition of the labels."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import binom

from computational_motifs import (
    BASE,
    COMPOSITIONS,
    diagnostic_order,
    identify,
    predictions,
)
from evaluate_j_search import digest, write
from evaluate_k_catalogue import events_in_blocks
from evaluate_k_memory import target

LOOKS = (1, 2, 4, 8, 16, 32, 64, 128)
TASKS = ("first", "last", "conditional_sum", "recent_max", "unknown", "mixed")
ALPHA = 0.05
MIN_MATCH = 0.8


def confirm(outputs, labels, candidate):
    """Fixed-look correction across all candidates and all planned checks."""
    if candidate is None:
        return None
    matches = int((outputs[candidate] == labels).sum())
    threshold = ALPHA / (len(outputs) * len(LOOKS))
    if binom.sf(matches - 1, len(labels), MIN_MATCH) <= threshold:
        return candidate
    return None


def run(plan):
    results = []
    drift = []
    catalogue = {**BASE, **COMPOSITIONS}
    for seed in plan["seeds"]:
        for task in TASKS:
            for ratio in (0.0, 0.1):
                # Candidate choice and reliability confirmation use independent panels.
                pool = events_in_blocks(seed, 128, 11)
                confirmation = events_in_blocks(seed + 1, 128, 11)
                pool_y, confirm_y = (target(task, b) for b in (pool, confirmation))
                for i, y in enumerate((pool_y, confirm_y)):
                    rng = np.random.default_rng(seed + 3 + i)
                    damaged = rng.random(len(y)) < ratio
                    y[damaged] = (y[damaged] + 1) % 8
                started = perf_counter()
                outputs = predictions(catalogue, pool)
                independent = predictions(catalogue, confirmation)
                prepared = perf_counter() - started
                for method in ("active", "random"):
                    started = perf_counter()
                    order = (
                        diagnostic_order(outputs, len(pool_y), len(pool_y))
                        if method == "active"
                        else np.random.default_rng(seed + 4).permutation(len(pool_y))
                    )
                    decision = None
                    for n in LOOKS:
                        idx = order[:n]
                        candidate = identify(
                            {k: v[idx] for k, v in outputs.items()}, pool_y[idx]
                        ).motif
                        decision = confirm(
                            {k: v[:n] for k, v in independent.items()},
                            confirm_y[:n],
                            candidate,
                        )
                        if decision:
                            break
                    results.append(
                        {
                            "seed": seed,
                            "task": task,
                            "noise": ratio,
                            "method": method,
                            "labels_total": 2 * n,
                            "selected": decision,
                            "correct": decision == task,
                            "pool_seconds": prepared,
                            "decision_seconds": perf_counter() - started,
                        }
                    )
        # The two synthetic deployment tasks keep X fixed. Only labels reveal drift.
        batch = events_in_blocks(seed + 456, 128, 11)
        panel = predictions(catalogue, batch)
        for before, after in (("first", "last"), ("last", "first"), ("first", "first")):
            verified = panel[before]
            labels = target(after, batch)
            alarm = None
            for n in LOOKS:
                contradictions = int((verified[:n] != labels[:n]).sum())
                if binom.sf(contradictions - 1, n, 0.1) <= ALPHA / len(LOOKS):
                    alarm = n
                    break
            drift.append(
                {
                    "seed": seed,
                    "initial": before,
                    "deployment": after,
                    "alarm_at_labels": alarm,
                }
            )
    return {"sequential": results, "drift": drift}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    frozen = args.directory / "frozen.json"
    if frozen.exists():
        raise FileExistsError(frozen)
    spec = {
        "seeds": [810337 + i * 107 for i in range(12)],
        "looks": LOOKS,
        "templates": TASKS,
        "source": digest(Path(__file__)),
        "alpha": ALPHA,
        "minimum": MIN_MATCH,
    }
    write(frozen, spec)
    write(args.directory / "results.json", {"frozen_sha": digest(frozen), **run(spec)})
