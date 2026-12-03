"""Compare recall-only and edit-aware training under identical memory-update rules."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from train_tiny_fast_weights import BATCH, KEYS, STEPS, VALUES, Memory


SEEDS = (2719, 4691, 7919)
EDIT_BUDGET = 0.8
TRAIN_SLOTS = 8
EVAL_SLOTS = 12
TASKS = (1, 2, 4)


def episode(generator, slots):
    keys = torch.rand((BATCH, KEYS), generator=generator).argsort(dim=-1)[:, :slots]
    old = torch.randint(VALUES, keys.shape, generator=generator)
    jumps = torch.randint(1, VALUES, keys.shape, generator=generator)
    return keys, old, (old + jumps) % VALUES


def evaluate_episode(model, data, n_writes, editor):
    keys, old, corrections = data
    address = F.normalize(model.address(keys), dim=-1)
    values = F.one_hot(old, VALUES).float()
    state = model.recurrent_state(address, values, torch.ones_like(keys))
    scale = model.output_scale.exp()
    clean = scale * (address @ state)
    for i in range(n_writes):
        target = F.one_hot(corrections[:, i], VALUES).float()
        current = (address[:, i:i+1] @ state).squeeze(1)
        residual = target - current
        if editor == "sham":
            residual = residual.roll(1, dims=-1)
        residual = residual / (residual.norm(dim=-1, keepdim=True) / EDIT_BUDGET).clamp_min(1)
        state = state + address[:, i, :, None] * residual[:, None, :]
    edited = scale * (address @ state)
    target = torch.cat((corrections[:, :n_writes], old[:, n_writes:]), dim=-1)
    return clean, edited, old, target


@torch.no_grad()
def score(model, cases, n_writes, editor):
    support = {"clean": 0, "edited": 0, "updated_all": 0, "protected_all": 0, "joint_and_clean": 0}
    for data in cases:
        clean, edited, old, targets = evaluate_episode(model, data, n_writes, editor)
        was_clean = (clean.argmax(-1) == old).all(-1)
        matching = edited.argmax(-1) == targets
        writes = matching[:, :n_writes].all(-1)
        protected = matching[:, n_writes:].all(-1)
        for key, success in zip(support, (was_clean, matching.all(-1), writes, protected,
                                          was_clean & writes & protected), strict=True):
            support[key] += int(success.sum())
    return {**support, "episodes": len(cases) * BATCH}


def run():
    torch.set_num_threads(1)
    rows = []
    for seed in SEEDS:
        train_gen = torch.Generator().manual_seed(seed)
        eval_gen = torch.Generator().manual_seed(seed + 100_000)
        train = [episode(train_gen, TRAIN_SLOTS) for _ in range(STEPS)]
        held = {n: [episode(eval_gen, n) for _ in range(32)] for n in (TRAIN_SLOTS, EVAL_SLOTS)}
        for objective in ("recall", "edit_aware"):
            torch.manual_seed(seed)
            model = Memory("delta")
            optimizer = torch.optim.AdamW(model.parameters(), lr=.02)
            start = perf_counter()
            for data in train:
                optimizer.zero_grad(set_to_none=True)
                clean, edited, old, new = evaluate_episode(model, data, 1, "bounded")
                loss = F.cross_entropy(clean.transpose(1, 2), old)
                if objective == "edit_aware":
                    updated_loss = F.cross_entropy(edited[:, 0], new[:, 0])
                    protected_loss = F.cross_entropy(edited[:, 1:].transpose(1, 2), old[:, 1:])
                    loss = loss + 0.5 * (updated_loss + protected_loss)
                loss.backward()
                optimizer.step()
            elapsed = perf_counter() - start
            results = {str(slots): {str(n): {editor: score(model, cases, n, editor)
                                             for editor in ("bounded", "sham")} for n in TASKS}
                       for slots, cases in held.items()}
            rows.append({"seed": seed, "objective": objective, "training_seconds": elapsed,
                         "parameters": sum(p.numel() for p in model.parameters()), "results": results})
            print(seed, objective, flush=True)
    return {"source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "device": "cpu",
            "torch": str(torch.__version__), "train_steps": STEPS, "batch_size": BATCH,
            "train_slots": TRAIN_SLOTS, "edit_budget_per_write": EDIT_BUDGET, "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf8")
