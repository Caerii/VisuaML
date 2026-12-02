"""Profile completed J scores and compare cheap spectral proxies offline."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluate_j_search import digest, train_step, write
from j_search_tasks import Task, held_out, score


def completed_scores(receipt):
    records = json.loads(receipt.read_text(encoding="utf8"))["rows"]
    counts = Counter()
    for row in records:
        if row["policy"] != "motif":
            continue
        final_rung = next((e for e in row["events"] if e.get("stage") == 12), None)
        counts[
            "never_reached"
            if final_rung is None
            else str(
                len(final_rung.get("partial_scores", final_rung.get("scores", {})))
            )
        ] += 1
    return dict(counts)


def effective_rank(matrix):
    energy = torch.linalg.svdvals(matrix.double()).square()
    mass = energy / energy.sum().clamp_min(1e-12)
    return float((-torch.xlogy(mass, mass).sum()).exp())


def rank_correlation(a, b):
    def ranks(data):
        x = np.asarray(data)
        return (x[:, None] > x).sum(1) + ((x[:, None] == x).sum(1) - 1) / 2

    x, y = ranks(a), ranks(b)
    return None if not x.std() or not y.std() else float(np.corrcoef(x, y)[0, 1])


def study():
    rows = []
    for seed in (63101, 63277, 63421, 63839, 63907, 63913):
        task = Task("source", seed)
        for ix in task.configs:
            times = {}
            t = perf_counter()
            state = {ix: [*task.build(ix), 0]}
            model = state[ix][0]
            times["initialization"] = perf_counter() - t
            t = perf_counter()
            # A zero-update proxy. Keep initialization fixed for subsequent training.
            x, y = task.dev
            logits = model(x[:32])[0]
            torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), y[:32].flatten()
            ).backward()
            proxy = float(
                sum(
                    p.grad.detach().square().sum()
                    for p in model.parameters()
                    if p.grad is not None
                )
            )
            times["initial_gradient"] = perf_counter() - t
            t = perf_counter()
            for _ in range(12):
                train_step(task, state, ix)
            times["warmup"] = perf_counter() - t
            with torch.no_grad():
                t = perf_counter()
                logits, port = model(x)
                mask = y != -100
                h = port[mask]
                h -= h.mean(0)
                loss = float(torch.nn.functional.cross_entropy(logits[mask], y[mask]))
                times["activations_loss"] = perf_counter() - t
                t = perf_counter()
                full = effective_rank(h)
                times["exact_rank"] = perf_counter() - t
                t = perf_counter()
                g = torch.Generator().manual_seed(84539)
                q = torch.randn(h.size(1), 8, generator=g)
                sketch = effective_rank(h[::8] @ q)
                times["rank_sketch"] = perf_counter() - t
                t = perf_counter()
                swapped = x.clone()
                swapped[:, 1], swapped[:, 3] = x[:, 3], x[:, 1]
                perturb = model(swapped)[0]
                affected = mask & ((x == x[:, :1]) | (x == x[:, 2:3]))
                effect = (logits - perturb)[affected].norm(dim=-1).mean().item()
                times["functional_forward"] = perf_counter() - t
                t = perf_counter()
                geometry_score = 0.05 * full + 0.2 * effect - loss
                times["predictor_arithmetic"] = perf_counter() - t
            t = perf_counter()
            for _ in range(60):
                train_step(task, state, ix)
            times["continue"] = perf_counter() - t
            rows.append(
                {
                    "seed": seed,
                    "candidate": ix,
                    "seconds": times,
                    "metrics": {
                        "loss": -loss,
                        "parameters": sum(p.numel() for p in model.parameters()),
                        "exact": full,
                        "sketch": sketch,
                        "functional": effect,
                        "geometry": geometry_score,
                        "zero_update": proxy,
                    },
                    "final": score("source", model, held_out("source", seed))[
                        "primary"
                    ],
                }
            )
    summary = {}
    for key in rows[0]["metrics"]:
        by_seed = [
            [r for r in rows if r["seed"] == seed]
            for seed in sorted({r["seed"] for r in rows})
        ]
        summary[key] = [
            rank_correlation(
                [r["metrics"][key] for r in group], [r["final"] for r in group]
            )
            for group in by_seed
        ]
    return rows, summary


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("j_receipt", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.optim.AdamW(torch.nn.Linear(1, 1).parameters())
    rows, ranks = study()
    write(
        args.output,
        {
            "j_archive_sha": digest(args.j_receipt),
            "partial_candidate_scores": completed_scores(args.j_receipt),
            "rows": rows,
            "rank_correlations": ranks,
        },
    )
