"""Compare spectral proxies against two-candidate halving under the recall cap."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_j_search import digest, evaluate, search, train_step, write
from evaluate_k_probe_cost import effective_rank
from j_search_tasks import Task, held_out, load_zoology

SEEDS = (621017, 621043, 621079, 621109, 621119, 621143)
PORTFOLIO = (1, 3)
POLICIES = ("static", "halving", "loss", "exact", "sketch")


def coefficients(archive, method):
    rows = [r for r in archive["rows"] if r["candidate"] in PORTFOLIO]
    x = np.asarray([[r["metrics"]["loss"], r["metrics"][method]] for r in rows])
    y = np.asarray([r["final"] for r in rows])
    center = x.mean(0)
    scale = np.maximum(x.std(0), 1e-8)
    z = (x - center) / scale
    beta = np.linalg.solve(z.T @ z + np.eye(2), z.T @ (y - y.mean()))
    return [center.tolist(), scale.tolist(), beta.tolist()]


@torch.no_grad()
def descriptor(model, task, method):
    x, y = task.dev
    logits, states = model(x)
    mask = y != -100
    loss = -float(F.cross_entropy(logits[mask], y[mask]))
    if method == "loss":
        return [loss]
    h = states[mask]
    h -= h.mean(0)
    if method == "sketch":
        rng = torch.Generator().manual_seed(84539)
        h = h[::8] @ torch.randn(h.size(1), 8, generator=rng)
    return [loss, effective_rank(h)]


def proxy_search(task, directory, policy, started, spec):
    deadline = started + spec["cap"]
    screening = started + 0.55 * spec["cap"]
    state = {3: [*task.build(3), 0]}
    chosen = 3
    saved = None
    probe_seconds = 0.0

    def save(ix):
        nonlocal saved
        slot = 1 - saved["slot"] if saved else 0
        path = directory / f"incumbent-{slot}.pt"
        torch.save(state[ix][0].state_dict(), path)
        sha = digest(path)
        now = perf_counter()
        if now <= deadline:
            saved = {
                "candidate": ix,
                "steps": state[ix][2],
                "seconds": now - started,
                "path": path.name,
                "sha256": sha,
                "slot": slot,
            }

    train_step(task, state, 3)
    save(3)
    values = {}
    for ix in (3, 1):
        if perf_counter() >= screening:
            break
        if ix not in state:
            state[ix] = [*task.build(ix), 0]
        while state[ix][2] < 12 and perf_counter() < screening:
            train_step(task, state, ix)
        if state[ix][2] < 12 or perf_counter() >= screening:
            break
        before = perf_counter()
        vector = descriptor(state[ix][0], task, policy)
        if policy == "loss":
            value = vector[0]
        else:
            center, scale, beta = spec["coefficients"][policy]
            value = float((np.asarray(vector) - center) / scale @ beta)
        probe_seconds += perf_counter() - before
        if perf_counter() <= screening:
            values[ix] = value
    if len(values) == len(PORTFOLIO):
        chosen = max(values, key=values.get)
    save(chosen)
    while perf_counter() < deadline - 0.05:
        until = state[chosen][2] + 12
        while state[chosen][2] < until and perf_counter() < deadline - 0.05:
            train_step(task, state, chosen)
        save(chosen)
    return {
        "checkpoint": saved,
        "wall_seconds": perf_counter() - started,
        "cap": spec["cap"],
        "scores_completed": len(values),
        "probe_seconds": probe_seconds,
    }


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("directory", "archive", "prior", "zoology"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    generator, upstream = load_zoology(args.zoology)
    prior = json.loads(args.prior.read_text(encoding="utf8"))
    if upstream != prior["upstream_sha256"]:
        raise ValueError("upstream mismatch")
    archive = json.loads(args.archive.read_text(encoding="utf8"))
    plan = args.directory / "frozen.json"
    if plan.exists():
        raise FileExistsError(plan)
    spec = {
        "cap": prior["configs"]["mqar"]["cap"],
        "seeds": SEEDS,
        "portfolio": PORTFOLIO,
        "policies": POLICIES,
        "archive": digest(args.archive),
        "source": digest(Path(__file__)),
        "coefficients": {m: coefficients(archive, m) for m in ("exact", "sketch")},
    }
    write(plan, spec)
    outcomes = []
    for seed in SEEDS:
        local = []
        for policy in np.random.default_rng(seed).permutation(POLICIES):
            started = perf_counter()
            folder = args.directory / str(seed) / policy
            folder.mkdir(parents=True)
            task = Task("mqar", seed, generator)
            task.configs = list(PORTFOLIO)
            if policy in ("static", "halving"):
                row = search(folder, task, policy, {"static": 3}, spec["cap"], started)
            else:
                row = proxy_search(task, folder, policy, started, spec)
            row.update({"seed": seed, "policy": policy})
            write(folder / "search.json", row)
            local.append((folder, task, row))
        target = held_out("mqar", seed, generator)
        for folder, task, row in local:
            outcomes.append({**row, "score": evaluate(folder, row, task, target)})
    write(
        args.directory / "results.json", {"frozen_sha": digest(plan), "rows": outcomes}
    )


if __name__ == "__main__":
    main()
