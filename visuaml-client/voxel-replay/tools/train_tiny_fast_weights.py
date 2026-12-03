"""Matched-data CPU pilot for learned addressing and conditional overwrites."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F


KEYS, VALUES, WIDTH, BATCH, STEPS = 32, 16, 16, 32, 120
KINDS = ("attention", "additive", "delta", "gated_delta")


def sample(generator, length, batch):
    """Query a visited key. Only authorized writes can change its value."""
    keys = torch.randint(KEYS, (batch, length), generator=generator)
    values = torch.randint(VALUES, (batch, length), generator=generator)
    allowed = torch.rand((batch, length), generator=generator) < .65
    allowed[:, 0] = True
    position = torch.randint(length, (batch,), generator=generator)
    row = torch.arange(batch)
    allowed[row, position] = True
    query = keys[row, position]
    time = torch.arange(length).expand(batch, -1)
    last = time.masked_fill(~((keys == query[:, None]) & allowed), -1).max(dim=1).values
    assert torch.all(last >= 0)
    return keys, values, allowed, query, values[row, last]


class Memory(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.address = nn.Embedding(KEYS, WIDTH)
        self.write_logits = nn.Parameter(torch.tensor([-1.0, 1.0]))
        if kind == "gated_delta":
            self.decay_logits = nn.Parameter(torch.tensor([3.0, 3.0]))
        self.output_scale = nn.Parameter(torch.tensor(2.0))
        if kind == "attention":
            self.recency = nn.Parameter(torch.tensor(0.0))

    def forward(self, keys, labels, allowed, query):
        addresses = F.normalize(self.address(keys), dim=-1)
        q = F.normalize(self.address(query), dim=-1)
        v = F.one_hot(labels, VALUES).float()
        permitted = allowed.long()
        if self.kind == "attention":
            scores = 6 * torch.einsum("bd,btd->bt", q, addresses)
            positions = torch.arange(keys.shape[1], dtype=scores.dtype) - keys.shape[1] + 1
            scores = scores + F.softplus(self.recency) * positions + self.write_logits[permitted]
            return self.output_scale.exp() * torch.einsum("bt,btv->bv", scores.softmax(-1), v)
        return self.output_scale.exp() * torch.einsum("bd,bdv->bv", q, self.recurrent_state(addresses, v, permitted))

    def recurrent_state(self, addresses, values, permitted):
        state = addresses.new_zeros((addresses.shape[0], WIDTH, VALUES))
        write = self.write_logits[permitted].sigmoid()
        decay = self.decay_logits[permitted].sigmoid() if self.kind == "gated_delta" else None
        for t in range(addresses.shape[1]):
            k = addresses[:, t]
            if decay is not None:
                state = state * decay[:, t, None, None]
            change = values[:, t]
            if self.kind != "additive":
                change = change - torch.einsum("bd,bdv->bv", k, state)
            state = state + k[:, :, None] * change[:, None, :] * write[:, t, None, None]
        return state


def score(model, data):
    correct = total = 0
    start = perf_counter()
    with torch.no_grad():
        for *features, targets in data:
            matches = model(*features).argmax(-1) == targets
            correct += matches.sum().item()
            total += targets.numel()
    return {"correct": correct, "examples": total, "seconds": perf_counter() - start}


def run():
    torch.set_num_threads(1)
    rows = []
    for seed in (247, 583, 961):
        training = torch.Generator().manual_seed(seed)
        evaluation = torch.Generator().manual_seed(seed + 10_000)
        train = [sample(training, 8 if i % 2 else 12, BATCH) for i in range(STEPS)]
        held = {n: [sample(evaluation, n, BATCH) for _ in range(16)] for n in (8, 24, 48)}
        # Rotate order across seeds to distribute process warmup effects.
        offset = (0, 1, 2)[len(rows) // len(KINDS)]
        for kind in KINDS[offset:] + KINDS[:offset]:
            torch.manual_seed(seed)
            model = Memory(kind)
            opt = torch.optim.AdamW(model.parameters(), lr=.02)
            start = perf_counter()
            for *features, expected in train:
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(model(*features), expected).backward()
                opt.step()
            seconds = perf_counter() - start
            rows.append({
                "seed": seed, "architecture": kind, "train_seconds": seconds,
                "parameters": sum(p.numel() for p in model.parameters()),
                "evaluation": {n: score(model, data) for n, data in held.items()},
                "write_or_validity": model.write_logits.tolist(),
                "retention": model.decay_logits.sigmoid().tolist() if kind == "gated_delta" else None,
            })
            print(kind, seed, flush=True)
    return {
        "torch": torch.__version__, "device": "cpu", "threads": 1, "steps": STEPS,
        "train_tokens_per_model": STEPS * BATCH * 10, "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf8")
