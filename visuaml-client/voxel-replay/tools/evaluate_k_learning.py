"""Matched teaching and causal geometry experiments on fresh seeds."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_j_search import digest, write
from evaluate_k_memory import generate, input_features, target
from evaluate_scope_development import Control, examples, measure

SEEDS = (410371, 410377, 410399, 410401, 410411, 410413)
STAGES = (0, 30, 90, 180)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.mid = nn.Sequential(nn.Linear(50, 32), nn.Tanh())
        self.out = nn.Linear(40, 8)
        self.trace = nn.Linear(32, 16)
        self.gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, side):
        hidden = self.mid(x)
        return self.out(torch.cat((hidden, side), 1)), self.trace(hidden)


def materials(seed, size, width):
    batch = generate(seed, size, width, "fresh")
    y = torch.from_numpy(target("last", batch))
    channels = F.one_hot(y, 8).float()
    trace = torch.zeros(size, 16)
    trace[:, :width] = torch.from_numpy(batch.events[:, :, 0] == batch.query[:, :1])
    return input_features(batch), y, channels, trace


@torch.no_grad()
def student_accuracy(model, data, enabled):
    x, y, channels, _ = data
    return float((model(x, channels * enabled)[0].argmax(1) == y).float().mean())


def teaching():
    rows = []
    for seed in SEEDS:
        train = materials(seed, 512, 8)
        test = materials(seed + 200000, 384, 12)
        x, y, side, trace = train
        batch = np.random.default_rng(seed).integers(len(y), size=(210, 32))
        for arm in (
            "zero",
            "fixed",
            "learned",
            "dropout",
            "alternating",
            "annealed",
            "intermediate",
            "distill",
        ):
            start = perf_counter()
            torch.manual_seed(seed)
            model = Student()
            opt = torch.optim.AdamW(model.parameters(), lr=0.01)
            stages = {}
            for i, ix in enumerate(batch):
                if i in STAGES:
                    stages[i] = {
                        "standalone": student_accuracy(model, test, 0),
                        "assisted": student_accuracy(model, test, 1),
                        "seconds": perf_counter() - start,
                    }
                # The final 30 updates are a common unguided adaptation period.
                scale = (
                    (
                        model.gate.sigmoid()
                        if arm == "learned"
                        else {
                            "zero": 0,
                            "fixed": 1,
                            "dropout": float(i % 3 == 0),
                            "alternating": float(i % 2 == 0),
                            "annealed": max(0, 1 - i / 120),
                            "intermediate": 0,
                            "distill": 1,
                        }.get(arm, 0)
                    )
                    if i < 180
                    else 0
                )
                logits, mid = model(x[ix], side[ix] * scale)
                loss = F.cross_entropy(logits, y[ix])
                if arm == "intermediate" and i < 180:
                    loss += 0.4 * F.binary_cross_entropy_with_logits(mid, trace[ix])
                if arm == "distill" and i < 180:
                    bare = model(x[ix], side[ix] * 0)[0]
                    loss += F.cross_entropy(bare, y[ix]) + 0.4 * F.kl_div(
                        bare.log_softmax(-1),
                        logits.detach().softmax(-1),
                        reduction="batchmean",
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            stages[210] = {
                "standalone": student_accuracy(model, test, 0),
                "seconds": perf_counter() - start,
            }
            rows.append({"seed": seed, "arm": arm, "stages": stages})
    return rows


@torch.no_grad()
def project(model, rank, aligned):
    weight = model.scope.weight
    initial_norm = weight.norm()
    if aligned:
        basis = torch.linalg.qr(model.scope_probe.weight.T).Q[:, :rank]
        reduced = basis @ (basis.T @ weight)
    else:
        u, s, v = torch.linalg.svd(weight, full_matrices=False)
        reduced = (u[:, :rank] * s[:rank]) @ v[:rank]
    weight.copy_(reduced * initial_norm / reduced.norm().clamp_min(1e-12))


def geometry():
    rows = []
    for seed in SEEDS:
        train = examples(np.random.default_rng(seed), 1024, "train")
        hold = examples(np.random.default_rng(seed + 310000), 512, "long")
        batch = np.random.default_rng(seed + 3).integers(len(train[0]), size=(180, 32))
        for arm in ("control", "sham", "initial", "persistent", "midpoint", "aligned"):
            torch.manual_seed(seed)
            start = perf_counter()
            model = Control("modular")
            opt = torch.optim.AdamW(model.parameters(), lr=0.003)
            if arm in ("initial", "persistent", "aligned"):
                project(model, 4, arm == "aligned")
            if arm == "sham":
                with torch.no_grad():
                    clean = model(hold[0])[0]
                    sign = torch.ones_like(model.scope.bias)
                    sign[::2] = -1
                    model.scope.weight.mul_(sign[:, None])
                    model.scope.bias.mul_(sign)
                    model.scope_probe.weight.mul_(sign)
                    model.merge.weight[:, : len(sign)].mul_(sign)
                    torch.testing.assert_close(
                        model(hold[0])[0], clean, atol=1e-6, rtol=0
                    )
            stages = {}
            for i in range(len(batch) + 1):
                if i == 90 and arm == "midpoint":
                    project(model, 4, False)
                if i in STAGES:
                    stages[i] = {
                        **measure(model, hold),
                        "seconds": perf_counter() - start,
                        "weight_rank": int(
                            torch.linalg.matrix_rank(model.scope.weight.detach())
                        ),
                    }
                if i < len(batch):
                    x, y, address, scope = (v[batch[i]] for v in train)
                    logits, gates, binding, _ = model(x)
                    loss = F.cross_entropy(logits, y) + 0.5 * (
                        F.cross_entropy(binding, address)
                        + F.binary_cross_entropy_with_logits(gates, scope.float())
                    )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    if arm == "persistent":
                        project(model, 4, False)
            rows.append({"seed": seed, "arm": arm, "stages": stages})
    return rows


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("teaching", "geometry"))
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    plan = args.directory / f"{args.phase}-plan.json"
    if plan.exists():
        raise FileExistsError(plan)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    write(
        plan,
        {
            "seeds": SEEDS,
            "stages": STAGES,
            "code": digest(Path(__file__)),
            "phase": args.phase,
        },
    )
    result = teaching() if args.phase == "teaching" else geometry()
    write(
        args.directory / f"{args.phase}.json",
        {"plan_sha": digest(plan), "rows": result},
    )
