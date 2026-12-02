"""Paired pilot studies for developmental geometry, scaffolding, and synthesis."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_developmental_architecture import Proposer, proposal_inputs
from evaluate_j_search import write
from evaluate_scope_development import (
    ADDRESSES,
    DEPTH,
    Control,
    examples,
    measure,
    solve_symbolic,
    verify,
)

SEEDS = (72529, 73883, 75391, 76753, 77981, 78697)
STAGES = (0, 10, 30, 120, 480)


def data(seed, count, split):
    return examples(np.random.default_rng(seed), count, split)


def geometry():
    results = []
    arms = ("clean", "sham", "alignment", "rank", "routing", "shuffled_aux", "no_aux")
    for seed in SEEDS:
        training = data(seed, 2048, "train")
        held = data(seed + 200000, 512, "long")
        batches = np.random.default_rng(seed).integers(2048, size=(480, 32))
        clean_logits = None
        for arm in arms:
            torch.manual_seed(seed)
            model = Control("modular")
            ref = model.scope_probe.weight
            sign = torch.ones_like(model.scope.bias)
            sign[::2] = -1
            with torch.no_grad():
                if arm == "sham":
                    model.scope.weight.mul_(sign[:, None])
                    model.scope.bias.mul_(sign)
                    ref.mul_(sign)
                    model.merge.weight[:, : len(sign)].mul_(sign)
                elif arm == "alignment":
                    ref.mul_(sign)
                elif arm == "rank":
                    original = model.scope.weight
                    u, s, vt = torch.linalg.svd(original, full_matrices=False)
                    clipped = s.clone()
                    clipped[4:] = 0
                    clipped *= s.norm() / clipped.norm()
                    original.copy_((u * clipped) @ vt)
                if arm == "routing":
                    # Rewire table slots without moving the query.
                    model.reference.weight[:, : 8 * ADDRESSES].copy_(
                        model.reference.weight[:, : 8 * ADDRESSES].roll(8, dims=1)
                    )
                logits = model(held[0])[0]
                if arm == "clean":
                    clean_logits = logits.clone()
                if arm == "sham":
                    torch.testing.assert_close(logits, clean_logits, atol=1e-6, rtol=0)
                delta = float((logits - clean_logits).square().mean().sqrt())
            opt = torch.optim.AdamW(model.parameters(), lr=0.003)
            saved = {}
            start = perf_counter()
            for step in range(STAGES[-1] + 1):
                if step in STAGES:
                    saved[step] = measure(model, held)
                if step == STAGES[-1]:
                    break
                x, y, target, scope = (a[batches[step]] for a in training)
                logits, gates, address, _ = model(x)
                if arm == "shuffled_aux":
                    target, scope = target.roll(1, 0), scope.roll(1, 0)
                auxiliary = F.cross_entropy(address, target)
                auxiliary += F.binary_cross_entropy_with_logits(gates, scope.float())
                loss = (
                    F.cross_entropy(logits, y)
                    + (0 if arm == "no_aux" else 0.5) * auxiliary
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            results.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "initial_rms_delta": delta,
                    "seconds": perf_counter() - start,
                    "stages": saved,
                }
            )
    return results


def scaffolding():
    results = []
    schedules = {
        "zero": lambda t: 0,
        "irrelevant": lambda t: 1,
        "fixed": lambda t: 1,
        "handcrafted": lambda t: 1,
        "scaled": lambda t: 0.35,
        "learned": lambda t: None,
        "temporary": lambda t: float(t < 35),
        "annealed": lambda t: max(0, 1 - t / 85),
        "removed": lambda t: float(t < 90),
        "distill": lambda t: float(t < 40),
    }

    @torch.no_grad()
    def validity(model, group, feature, factor, edit="clean"):
        base, motif = proposal_inputs(group, feature)
        if edit == "shuffle":
            motif = motif.roll(1, 0)
        elif edit == "corrupt":
            motif = motif.roll(1, 1)
        answers = torch.stack([o.argmax(1) for o in model(base, motif, factor)], 1)
        return float(
            np.mean(
                [verify(x, y) for x, y in zip(group, answers.tolist(), strict=True)]
            )
        )

    thresholds = (0.10, 0.25, 0.50)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        group = np.array(list(product(range(8), repeat=3)))
        rng.shuffle(group)
        train, held = group[:384], group[384:]
        shifted = held[(held[:, 0] - held[:, 2]) % 8 < 4]
        batches = rng.integers(384, size=(480, 24))
        targets = torch.tensor([solve_symbolic(x) for x in train])
        for arm, schedule in schedules.items():
            torch.manual_seed(seed)
            model = Proposer()
            opt = torch.optim.AdamW(model.parameters(), lr=0.01)
            feature = "irrelevant" if arm == "irrelevant" else "fixed"
            base, motif = proposal_inputs(train, feature)
            stages = {}
            started = perf_counter()
            first = dict.fromkeys(thresholds)
            for step, ix in enumerate(batches, 1):
                a, b, y = base[ix], motif[ix], targets[ix]
                factor = schedule(step - 1)
                loss = sum(
                    F.cross_entropy(o, y[:, i])
                    for i, o in enumerate(model(a, b, factor))
                )
                if arm == "distill":
                    with torch.no_grad():
                        teacher = model(a, b, 1)
                    loss += 0.4 * sum(
                        F.kl_div(o.log_softmax(1), t.softmax(1), reduction="batchmean")
                        for o, t in zip(model(a, b, 0), teacher, strict=True)
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step not in (10, 20, 30, 60, 90, 120, 240, 360, 480):
                    continue
                val = [
                    validity(model, cases, feature, schedule(step))
                    for cases in (held, shifted)
                ]
                seconds = perf_counter() - started
                stages[step] = {
                    "validity": val,
                    "seconds": seconds,
                    "gate": factor
                    if factor is not None
                    else float(model.gate.sigmoid().detach()),
                }
                for threshold, outcome in first.items():
                    if outcome is None and min(val) >= threshold:
                        first[threshold] = {
                            "steps": step,
                            "examples_seen": 24 * step,
                            "seconds": seconds,
                        }
            final = {
                edit: [
                    validity(model, cases, feature, factor, edit)
                    for cases in (held, shifted)
                ]
                for edit, factor in (
                    ("clean", schedule(480)),
                    ("removed", 0),
                    ("shuffle", 1),
                    ("corrupt", 1),
                )
            }
            results.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "stages": stages,
                    "first": first,
                    "terminal_ablations": final,
                }
            )
    return results


class GraphModel(nn.Module):
    """Two message branches composed by one typed binary tensor operator."""

    def __init__(self, spec):
        super().__init__()
        scope, ref, combine = spec
        self.spec = spec
        self.embedding = nn.Embedding(32, 8)
        self.left = nn.Sequential(nn.Linear(DEPTH * 8, 16), nn.Tanh())
        width = 8 if ref == "factorized" else 16
        self.right = nn.Sequential(
            nn.Linear((ADDRESSES + 1) * 8, width), nn.Tanh(), nn.Linear(width, 16)
        )
        self.route = nn.Linear(16, 16)
        self.output = nn.Linear(16, ADDRESSES + 1)

    def forward(self, x, use_router=True):
        scope, _, combine = self.spec
        emb = self.embedding(x)
        left = self.left(emb[:, :DEPTH].flatten(1))
        right = self.right(emb[:, DEPTH:].flatten(1))
        if use_router:
            if scope == "route":
                right = right * self.route(left).sigmoid()
            else:
                right = right + self.route(left)
        merged = left * right if combine == "product" else left + right
        return self.output(merged.tanh())


def harvest(pool):
    starts = perf_counter()
    source = []
    for seed in (55091, 55109):
        train = data(seed, 1024, "train")
        dev = data(seed + 91, 256, "binding")
        labels = dev[1] < ADDRESSES
        batches = np.random.default_rng(seed).integers(1024, size=(120, 32))
        for ix, spec in enumerate(pool):
            torch.manual_seed(seed)
            model = GraphModel(spec)
            opt = torch.optim.AdamW(model.parameters(), lr=0.003)
            for rows in batches:
                loss = F.cross_entropy(model(train[0][rows]), train[1][rows])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.no_grad():
                active = model(dev[0][labels])
                inactive = model(dev[0][labels], use_router=False)
                base = F.cross_entropy(active, dev[1][labels])
                delta = F.cross_entropy(inactive, dev[1][labels]) - base
            source.append(
                {
                    "seed": seed,
                    "graph": ix,
                    "loss": float(base),
                    "router_ablation": float(delta),
                    "updates": len(batches),
                }
            )
    # Index evidence for each composable operator independently.
    index = {}
    for axis in range(3):
        for kind in sorted({spec[axis] for spec in pool}):
            records = [r for r in source if pool[r["graph"]][axis] == kind]
            index[kind] = {
                "score": float(np.mean([r["loss"] for r in records])),
                "mean_ablation_log_loss": float(
                    np.mean([r["router_ablation"] for r in records])
                ),
                "source_arms": len(records),
            }
    return source, index, perf_counter() - starts


def synthesis():
    """Bounded graph construction diagnostic with equal trial and update quotas."""
    pool = list(
        product(("route", "residual"), ("factorized", "dense"), ("product", "sum"))
    )
    results = []
    catalogue, index, harvest_seconds = harvest(pool)
    for seed in SEEDS:
        tr = data(seed, 2048, "train")
        dev = data(seed + 1, 256, "composition")
        held = data(seed + 200000, 512, "long")
        valid = held[1] < ADDRESSES
        batch = np.random.default_rng(seed).integers(2048, size=(180, 32))
        for method in (
            "random",
            "evolutionary",
            "conventional",
            "motif",
            "harvested",
            "shuffled_catalogue",
        ):
            rng = np.random.default_rng(seed)
            visited = {}
            start = perf_counter()
            values = [sum(index[m]["score"] for m in spec) for spec in pool]
            if method == "shuffled_catalogue":
                values = rng.permutation(values)
            candidates = []
            for trial in range(4):
                remaining = [i for i in range(len(pool)) if i not in visited]
                if trial and method == "evolutionary":
                    parent = min(visited, key=visited.get)
                    adjacent = [
                        i
                        for i in remaining
                        if sum(
                            a != b for a, b in zip(pool[i], pool[parent], strict=True)
                        )
                        == 1
                    ]
                    ix = int(rng.choice(adjacent or remaining))
                elif method in ("harvested", "shuffled_catalogue"):
                    ix = min(remaining, key=lambda i: values[i])
                elif method == "conventional":
                    ix = min(remaining, key=lambda i: (pool[i][1] != "factorized", i))
                elif method == "motif":
                    ix = min(
                        remaining,
                        key=lambda i: (pool[i][0] != "route", pool[i][2] != "sum", i),
                    )
                else:
                    ix = int(rng.choice(remaining))
                torch.manual_seed(seed)
                model = GraphModel(pool[ix])
                opt = torch.optim.AdamW(model.parameters(), lr=0.003)
                for step in range(30):
                    ind = batch[step]
                    loss = F.cross_entropy(model(tr[0][ind]), tr[1][ind])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    visited[ix] = float(F.cross_entropy(model(dev[0]), dev[1]))
                candidates.append((ix, model, opt))
            winner = min(candidates, key=lambda x: visited[x[0]])
            ix, model, opt = winner
            for ind in batch[30:]:
                loss = F.cross_entropy(model(tr[0][ind]), tr[1][ind])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            seconds = perf_counter() - start
            with torch.no_grad():
                guesses = model(held[0]).argmax(1)
                errors = torch.nonzero(valid & (guesses != held[1])).flatten()
                failure = (
                    None
                    if not len(errors)
                    else {
                        "tokens": held[0][errors[0]].tolist(),
                        "expected": int(held[1][errors[0]]),
                        "predicted": int(guesses[errors[0]]),
                    }
                )
                accuracy = float((guesses[valid] == held[1][valid]).float().mean())
            results.append(
                {
                    "seed": seed,
                    "method": method,
                    "seconds": seconds,
                    "choices": list(visited),
                    "development_loss": visited,
                    "selected": ix,
                    "accuracy": accuracy,
                    "failure_witness": failure,
                    "parameter_count": sum(p.numel() for p in model.parameters()),
                }
            )
    return {
        "grammar": pool,
        "records": results,
        "harvest_seconds": harvest_seconds,
        "source_records": catalogue,
        "index": index,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("geometry", "scaffolding", "synthesis"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    func = {"geometry": geometry, "scaffolding": scaffolding, "synthesis": synthesis}[
        args.phase
    ]
    write(args.output, {"phase": args.phase, "paired_seeds": SEEDS, "results": func()})
