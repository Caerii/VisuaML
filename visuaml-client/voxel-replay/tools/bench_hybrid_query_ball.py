"""Check a conservative query-ball guard bound against native hybrid reads."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bench_hybrid_refinement_gate import OBJECTIVES, READS, SEED_DOSE, logits
from train_hybrid_editable_memory import HybridMemory, SEEDS, episode
from visuaml.fast_weights.query_ball import hybrid_margin_lower


EPISODES = 128
RADII = (.05, .10, .20, .35)
CUSHION = 1e-6


def measure(model, item, rng, total):
    source = model.prefill(item.keys, item.old, item.chart_a)
    q = source.address[0, :READS]
    old = item.old[0, :READS]
    desired = old.clone()
    desired[0] = item.replacements[0, 0]
    seed = model.edit(source, item.replacements, 1, SEED_DOSE)[0]
    base = logits(model, source, q, torch.zeros_like(seed)).argmax(-1)
    if not torch.equal(base, old):
        return
    total["eligible"] += 1
    edited = logits(model, source, q, seed)
    if not torch.equal(edited.argmax(-1), desired):
        return
    total["admitted"] += 1
    labels = source.facts[0].argmax(-1).numpy()
    full = source.recurrent[0] + seed
    strengths = model.attention_weight.sigmoid().item(), model.delta.output_scale.exp().item()
    temperature = model.temperature.exp().item()
    rivals = edited.topk(2, dim=-1).indices[:, 1]
    opposing = F.normalize((full[:, rivals] - full[:, desired]).T, dim=-1)
    directions = F.normalize(torch.randn(12, *q.shape, generator=rng), dim=-1)
    directions = torch.cat([opposing.unsqueeze(0), directions])
    for radius in RADII:
        bucket = f"r{radius:g}"
        bound = np.stack([hybrid_margin_lower(x.numpy(), source.address[0].numpy(), labels,
                                              full.numpy(), int(y), radius, temperature, *strengths)
                          for x, y in zip(q, desired, strict=True)])
        # The small inward step keeps the FP32 sample inside the stated ball.
        moved = q + (radius * .99999)*directions
        max_distance = float((moved-q).norm(dim=-1).max())
        if max_distance > radius:
            raise AssertionError("Sample escaped the query ball.")
        sampled = logits(model, source, moved, seed)
        target = sampled.gather(-1, desired[None,:,None].expand(len(moved), -1, 1))
        actual = (target-sampled).numpy()
        finite = np.isfinite(bound)
        exceed = float(np.max(bound[finite][None]-actual[:,finite]))
        total["max_sample_undershoot"] = max(total["max_sample_undershoot"],exceed)
        total["native_read_probes"] += len(moved) * len(q)
        if exceed > CUSHION:
            raise AssertionError("Native read margin fell below its query-ball bound.")
        certified = bool((bound[finite] > CUSHION).all())
        pass_sample = bool(sampled.argmax(-1).eq(desired).all())
        total[f"{bucket}_certified"] += certified
        total[f"{bucket}_sample_passed"] += pass_sample
        if certified and not pass_sample:
            raise AssertionError("A certified query yielded a changed winner.")


@torch.no_grad()
def run(path):
    torch.set_num_threads(1)
    weights = torch.load(path, weights_only=True, map_location="cpu")
    results = {}
    for objective in OBJECTIVES:
        aggregate = Counter()
        for seed in SEEDS:
            g = torch.Generator().manual_seed(seed+742132)
            model = HybridMemory().eval()
            model.load_state_dict(weights[f"{seed}:{objective}"])
            counts = Counter()
            for _ in range(EPISODES):
                measure(model, episode(g, 14, .65, batch=1), g, counts)
            for key, value in counts.items():
                if key == "max_sample_undershoot":
                    aggregate[key] = max(aggregate[key],value)
                else:
                    aggregate[key] += value
        results[objective] = dict(aggregate)
    return {"artifact_sha256": sha256(path.read_bytes()).hexdigest(),
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "episodes_per_checkpoint": EPISODES, "radii": RADII, "fp_cushion": CUSHION,
            "results": results}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.checkpoint), indent=2, allow_nan=False)+"\n", encoding="utf8")
