"""Measure the reusable cost of a fixed-query sparse attention compression."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from visuaml.fast_weights.sparse_attention import sparse_attention_components


LENGTHS = (32, 256, 2048, 8192)
REPEATS = 72


def measure(length):
    rng = torch.Generator().manual_seed(142857 + length)
    q, key, v = [torch.randn(shape, generator=rng) for shape in
                 ((4, 128), (4, length, 128), (4, length, 128))]
    q = q / q.shape[-1]**.5
    slots = [length//4, length//2]
    dk = torch.randn(4, 2, 128, generator=rng, requires_grad=True)
    dv = torch.randn(4, 2, 128, generator=rng, requires_grad=True)

    clean_logits = torch.bmm(key, q.unsqueeze(-1)).squeeze(-1)

    def compressed_inputs():
        probability = clean_logits.softmax(-1)
        untouched = probability.clone()
        untouched[:, slots] = 0.
        return (probability[:, slots], v[:, slots],
                (untouched.sum(-1), (untouched.unsqueeze(-1)*v).sum(dim=1)))

    def dense():
        updated = clean_logits.clone()
        updated[:, slots] += (q.unsqueeze(1)*dk).sum(-1)
        p = updated.softmax(-1)
        return torch.bmm(p.unsqueeze(1), v).squeeze(1) + (p[:, slots].unsqueeze(-1)*dv).sum(dim=1)

    packed = compressed_inputs()
    base = packed[2][1] + (packed[0].unsqueeze(-1)*packed[1]).sum(dim=1)
    def sparse():
        delta = (q.unsqueeze(1)*dk).sum(-1)
        return base + sum(sparse_attention_components(*packed, delta, dv))

    def step(fn):
        value = fn()
        return value, torch.autograd.grad(value.square().sum(), (dk, dv))

    lhs, lg = step(dense)
    rhs, rg = step(sparse)
    torch.testing.assert_close(lhs, rhs, rtol=1e-4, atol=1e-5)
    for a, b in zip(lg, rg, strict=True):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=1e-5)
    schedules = {"dense": [], "sparse": [], "prepare": []}
    for r in range(REPEATS):
        for mode, f in (("sparse", sparse), ("dense", dense)) if r % 2 else (("dense", dense), ("sparse", sparse)):
            tick = perf_counter()
            step(f)
            schedules[mode].append(perf_counter()-tick)
        tick = perf_counter()
        compressed_inputs()
        schedules["prepare"].append(perf_counter()-tick)
    data = {k: median(t) for k,t in schedules.items()}
    savings = data["dense"] - data["sparse"]
    return {"length": length, "median_seconds": data,
            "prep_break_even_steps": data["prepare"]/savings if savings > 0 else None,
            "output_max_error": float((lhs-rhs).detach().abs().max()),
            "gradient_max_error": max(float((a-b).abs().max()) for a,b in zip(lg,rg,strict=True))}


def run():
    torch.set_num_threads(2)
    return {"device": "cpu", "torch": torch.__version__, "threads": torch.get_num_threads(),
            "heads": 4, "width": 128, "edited_slots": 2, "repeats": REPEATS,
            "rows": [measure(length) for length in LENGTHS]}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(), indent=2, allow_nan=False)+"\n", encoding="utf8")
