"""Separate catalogue coverage from retrieval on independently sampled event tasks."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from computational_motifs import BASE, COMPOSITIONS, EventBatch, identify, predictions
from evaluate_j_search import digest, write
from evaluate_k_memory import accuracy, fit, generate, target

TASKS = ("first", "count", "related_first", "conditional_sum", "recent_max", "unknown")
SEEDS = (84019, 84121, 84349, 84439, 84631, 84649)


def events_in_blocks(seed, n, width):
    """Generate bursty keys using a different sampler from the source stream."""
    rng = np.random.default_rng(seed)
    rows = []
    queries = []
    for _ in range(n):
        start = int(rng.integers(4))
        seq = [(start + (step // 3)) % 4 for step in range(width)]
        if rng.random() < 0.5:
            seq.reverse()
        rows.append(
            [(key, int(rng.integers(8)), int(rng.random() > 0.4)) for key in seq]
        )
        queries.append((int(rng.integers(4)), int(rng.integers(2))))
    return EventBatch(np.asarray(rows), np.asarray(queries))


def harvest():
    started = perf_counter()
    mined = dict(BASE)
    witnesses = []
    # Admit expressions on source-only examples, including a second validation set.
    for i, semantic in enumerate(("conditional_sum", "recent_max", "recent_count")):
        chosen = None
        for n, seed in ((48, 81737), (80, 91241)):
            panel = generate(seed + i * 131, n, 9, "skew")
            trial = identify(
                predictions({**BASE, **COMPOSITIONS}, panel),
                target(semantic, panel),
                minimum=0.97,
                margin=0.08,
            )
            if trial.status != "matched" or (chosen and chosen != trial.motif):
                chosen = None
                break
            chosen = trial.motif
        if chosen in COMPOSITIONS:
            mined[chosen] = COMPOSITIONS[chosen]
        witnesses.append({"source_semantics": semantic, "chosen": chosen})
    return mined, witnesses, perf_counter() - started


def run(plan, mined):
    panels = {
        "base": dict(BASE),
        "harvested": mined,
        "oracle_content": {**BASE, **COMPOSITIONS},
    }
    out = []
    for seed in plan["seeds"]:
        for i, semantic in enumerate(plan["tasks"]):
            train = events_in_blocks(seed + i * 131, 256, 8)
            diagnostic = events_in_blocks(seed + i * 131 + 1, 64, 9)
            yt, yd = target(semantic, train), target(semantic, diagnostic)
            decisions = {
                name: identify(predictions(cat, diagnostic), yd)
                for name, cat in panels.items()
            }
            opts = [None, *sorted(set().union(*panels.values()))]
            models = {}
            for op in opts:
                before = perf_counter()
                model, _, checkpoint = fit(seed, train, yt, op, before + 3.0, 32)
                model, updates = checkpoint(before + 3.0)
                models[op] = (model, updates, perf_counter() - before)
            held = events_in_blocks(seed + i * 131 + 900000, 128, 12)
            outcomes = {
                op: accuracy(m, held, target(semantic, held), op)
                for op, (m, _, _) in models.items()
            }
            for name, catalogue in panels.items():
                options = (None, *catalogue)
                oracle = max(options, key=outcomes.get)
                decision = decisions[name]
                chosen = decision.motif
                symbolic = (
                    float(
                        np.mean(catalogue[chosen].apply(held) == target(semantic, held))
                    )
                    if chosen is not None
                    else 0.0
                )
                out.append(
                    {
                        "seed": seed,
                        "task": semantic,
                        "catalogue": name,
                        "decision": decision.status,
                        "selected": chosen,
                        "accuracy": outcomes[chosen],
                        "symbolic": symbolic,
                        "oracle_best": oracle,
                        "oracle_accuracy": outcomes[oracle],
                        "oracle_screen_seconds": sum(models[op][2] for op in options),
                        "selection_train_seconds": models[chosen][2],
                        "updates": models[chosen][1],
                    }
                )
    return out


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    plan = args.directory / "frozen.json"
    if plan.exists():
        raise FileExistsError(plan)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.optim.AdamW(torch.nn.Linear(1, 1).parameters())
    mined, witnesses, expense = harvest()
    spec = {
        "seeds": SEEDS,
        "tasks": TASKS,
        "harvested": list(mined),
        "source": digest(Path(__file__)),
        "source_witnesses": witnesses,
    }
    write(plan, spec)
    write(
        args.directory / "results.json",
        {
            "frozen_sha": digest(plan),
            "harvest_seconds": expense,
            "rows": run(spec, mined),
        },
    )
