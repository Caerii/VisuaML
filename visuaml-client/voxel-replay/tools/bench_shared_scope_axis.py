"""Estimate one shared synthetic scope axis and evaluate new keys."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from bench_hybrid_refinement_gate import logits
from train_hybrid_editable_memory import HybridMemory, SEEDS
from train_tiny_fast_weights import KEYS, VALUES, WIDTH


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(1)
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    counts = Counter()
    for seed in SEEDS:
        model = HybridMemory().eval()
        model.load_state_dict({**weights[f"{seed}:cross_context"],
                               "nuisance": weights[f"{seed}:recall"]["nuisance"]})
        g = torch.Generator().manual_seed(seed + 5178941)
        axis = F.normalize(torch.randn(1, 1, WIDTH, generator=g), dim=-1)
        signs = torch.tensor([1., -1.])[None, :, None]
        examples = F.normalize(torch.randn(16, 2, WIDTH, generator=g), dim=-1)
        estimated = F.normalize((axis * signs + .5 * examples).mul(signs).mean((0, 1)), dim=-1)
        alternate = torch.randn(WIDTH, generator=g)
        alternate = F.normalize(alternate - (alternate @ axis.reshape(-1)) * axis.reshape(-1), dim=-1)
        shifted_axis = (axis.reshape(-1) + alternate) / (2 ** .5)
        fresh_examples = F.normalize(torch.randn(16, 2, WIDTH, generator=g), dim=-1)
        refreshed = {}
        for name, true_axis in (("stable", axis.reshape(-1)), ("shifted", shifted_axis)):
            direction = F.normalize((true_axis * signs + .5 * fresh_examples).mul(signs).mean((0, 1)), dim=-1)
            detected = bool(estimated @ direction < .95)
            counts[f"{name}_detected"] += int(detected)
            refreshed[name] = direction if detected else estimated
        for _ in range(256):
            key = torch.randint(KEYS, (1, 1), generator=g).expand(1, 2)
            first = torch.randint(VALUES, (1,), generator=g)
            second = (first + torch.randint(1, VALUES, (1,), generator=g)) % VALUES
            labels = torch.stack((first, second), dim=1)
            chart = axis * signs
            source = model.prefill(key, labels, chart)
            noise = F.normalize(torch.randn(3, 2, WIDTH, generator=g), dim=-1)
            for name, direction in (("true", axis.reshape(-1)), ("estimated", estimated),
                                    ("stable_adaptive", refreshed["stable"])):
                projections = ((chart + 4 * noise) * direction).sum(-1)
                canonical = projections.sign().sum(0).sign()[None, :, None] * direction
                queries = model.encode(key, canonical)
                output = logits(model, source, queries[0], torch.zeros_like(source.recurrent[0])).argmax(-1)
                counts[f"{name}_both_exact"] += int(output.eq(labels[0]).all())
            shifted_chart = shifted_axis[None, None, :] * signs
            shifted_source = model.prefill(key, labels, shifted_chart)
            for name, direction in (("shifted_true", shifted_axis), ("shifted_old_estimate", estimated),
                                    ("shifted_adaptive", refreshed["shifted"])):
                projections = ((shifted_chart + 4 * noise) * direction).sum(-1)
                canonical = projections.sign().sum(0).sign()[None, :, None] * direction
                queries = model.encode(key, canonical)
                output = logits(model, shifted_source, queries[0],
                                torch.zeros_like(shifted_source.recurrent[0])).argmax(-1)
                counts[f"{name}_both_exact"] += int(output.eq(labels[0]).all())
            counts["pairs"] += 1
    return {"checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "training_pairs": 16,
            "counts": counts}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + "\n", encoding="utf8")
