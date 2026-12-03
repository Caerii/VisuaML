"""Matched hybrid attention–recurrent editability experiment with fresh address charts."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from train_tiny_fast_weights import BATCH, KEYS, VALUES, WIDTH, Memory


SEEDS = (3413, 5867, 8219)
STEPS = 180
DOSES = (.35, .65, 1.)
TRAIN_DOSE = .8


@dataclass
class Episode:
    keys: torch.Tensor
    old: torch.Tensor
    replacements: torch.Tensor
    chart_a: torch.Tensor
    chart_b: torch.Tensor


def episode(g, slots, distortion, batch=BATCH):
    keys = torch.rand(batch, KEYS, generator=g).argsort(dim=-1)[:, :slots]
    old = torch.randint(VALUES, keys.shape, generator=g)
    new = (old + torch.randint(1, VALUES, keys.shape, generator=g)) % VALUES
    charts = distortion * F.normalize(torch.randn(2, batch, slots, WIDTH, generator=g), dim=-1)
    return Episode(keys, old, new, charts[0], charts[1])


@dataclass
class State:
    address: torch.Tensor
    facts: torch.Tensor
    recurrent: torch.Tensor


class HybridMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = Memory("delta")
        self.nuisance = nn.Parameter(torch.tensor(0.))
        self.attention_weight = nn.Parameter(torch.tensor(0.))
        self.temperature = nn.Parameter(torch.tensor(1.3))

    def encode(self, keys, chart):
        return F.normalize(F.normalize(self.delta.address(keys), dim=-1) +
                           F.softplus(self.nuisance) * chart, dim=-1)

    def prefill(self, keys, labels, chart):
        address = self.encode(keys, chart)
        facts = F.one_hot(labels, VALUES).float()
        state = self.delta.recurrent_state(address, facts, torch.ones_like(keys))
        return State(address, facts, state)

    def logits(self, state, offset=None):
        recurring = state.recurrent if offset is None else state.recurrent + offset
        scores = self.temperature.exp() * (state.address @ state.address.transpose(-1, -2))
        attention = scores.softmax(-1) @ state.facts
        alpha = self.attention_weight.sigmoid()
        return self.delta.output_scale.exp() * (alpha * attention + (1 - alpha) * (state.address @ recurring))

    def edit(self, source, desired, number, dose):
        """Compute bounded recurrent changes from the source chart only."""
        offset = torch.zeros_like(source.recurrent)
        for i in range(number):
            address = source.address[:, i:i+1]
            residual = F.one_hot(desired[:, i], VALUES).float() - (address @ (source.recurrent + offset)).squeeze(1)
            residual = residual / (residual.norm(dim=-1, keepdim=True) / dose).clamp_min(1)
            offset = offset + address.transpose(-1, -2) * residual[:, None]
        return offset


def desired_labels(item, writes):
    return torch.cat((item.replacements[:, :writes], item.old[:, writes:]), dim=-1)


def cross_entropy(logits, target):
    return F.cross_entropy(logits.transpose(1, 2), target)


def train(seed, objective, batches):
    torch.manual_seed(seed)
    model = HybridMemory()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.02)
    start = perf_counter()
    for item in batches:
        optimizer.zero_grad(set_to_none=True)
        a = model.prefill(item.keys, item.old, item.chart_a)
        b = model.prefill(item.keys, item.old, item.chart_b)
        loss = .5 * (cross_entropy(model.logits(a), item.old) + cross_entropy(model.logits(b), item.old))
        if objective != "recall":
            patch = model.edit(a, item.replacements, 1, TRAIN_DOSE)
            want = desired_labels(item, 1)
            logits = model.logits(a, patch)
            if objective == "cross_context":
                # Keep the local objective and add transfer under an independent chart.
                loss += .5 * cross_entropy(logits, want) + .5 * cross_entropy(model.logits(b, patch), want)
            else:
                loss += cross_entropy(logits, want)
        loss.backward()
        optimizer.step()
    return model.eval(), perf_counter() - start


@torch.no_grad()
def evaluate(model, batches, writes):
    """Count the first verified dose and report protected reads independently."""
    stats = {"episodes": 0, "clean_pair": 0, "source_joint": 0, "target_joint": 0, "protected_pair": 0,
             "joint": 0, "clean_and_joint": 0, "dose_trials": 0, "address_cosine_sum": 0.}
    start = perf_counter()
    for item in batches:
        a = model.prefill(item.keys, item.old, item.chart_a)
        b = model.prefill(item.keys, item.old, item.chart_b)
        clean = ((model.logits(a).argmax(-1) == item.old) & (model.logits(b).argmax(-1) == item.old)).all(-1)
        want = desired_labels(item, writes)
        joint = torch.zeros_like(clean)
        for dose in DOSES:
            stats["dose_trials"] += int((~joint).sum())
            offset = model.edit(a, item.replacements, writes, dose)
            source = model.logits(a, offset).argmax(-1) == want
            target = model.logits(b, offset).argmax(-1) == want
            joint |= (source & target).all(-1)
        stats["episodes"] += len(clean)
        stats["clean_pair"] += int(clean.sum())
        stats["source_joint"] += int(source.all(-1).sum())
        stats["target_joint"] += int(target.all(-1).sum())
        stats["protected_pair"] += int((source[:, writes:] & target[:, writes:]).all(-1).sum())
        stats["joint"] += int(joint.sum())
        stats["clean_and_joint"] += int((clean & joint).sum())
        stats["address_cosine_sum"] += float((a.address * b.address).sum(-1).mean(-1).sum())
    stats["seconds"] = perf_counter() - start
    return stats


def run(checkpoint):
    torch.set_num_threads(1)
    rows = []
    models = {}
    for seed in SEEDS:
        g = torch.Generator().manual_seed(seed)
        batches = [episode(g, 8, .45 if i % 2 else .65) for i in range(STEPS)]
        held = torch.Generator().manual_seed(seed + 100_000)
        suites = {key: [episode(held, slots, shift) for _ in range(24)] for key, slots, shift in
                  (("matched", 8, .65), ("longer", 14, .65), ("shifted", 14, 1.25))}
        for objective in ("recall", "local", "cross_context"):
            model, elapsed = train(seed, objective, batches)
            rows.append({"seed": seed, "training": objective, "train_seconds": elapsed,
                         "parameters": sum(p.numel() for p in model.parameters()),
                         "nuisance_gain": float(F.softplus(model.nuisance).detach()),
                         "tests": {name: {str(n): evaluate(model, suite, n) for n in (1, 2, 4)}
                                   for name, suite in suites.items()}})
            models[f"{seed}:{objective}"] = model.state_dict()
            print(seed, objective, flush=True)
    torch.save(models, checkpoint)
    return {"source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "device": "cpu",
            "training_steps": STEPS, "batch_size": BATCH, "dose_ladder": DOSES,
            "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(), "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2, allow_nan=False) + "\n", encoding="utf8")
