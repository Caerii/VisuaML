"""Test same-key, different-scope retrieval under sensitivity interventions."""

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
    results = {name: Counter() for name in ("trained", "near_zero", "recall_sensitivity")}
    for seed in SEEDS:
        base = weights[f"{seed}:cross_context"]
        recall = weights[f"{seed}:recall"]
        models = {}
        for name, state in (("trained", base),
                            ("near_zero", {**base, "nuisance": torch.tensor(-20.)}),
                            ("recall_sensitivity", {**base, "nuisance": recall["nuisance"]})):
            model = HybridMemory().eval()
            model.load_state_dict(state)
            models[name] = model
        g = torch.Generator().manual_seed(seed + 4317021)
        for _ in range(256):
            key = torch.randint(KEYS, (1, 1), generator=g).expand(1, 2)
            first = torch.randint(VALUES, (1,), generator=g)
            second = (first + torch.randint(1, VALUES, (1,), generator=g)) % VALUES
            labels = torch.stack((first, second), dim=1)
            direction = F.normalize(torch.randn(1, 1, WIDTH, generator=g), dim=-1)
            chart = torch.cat((direction, -direction), dim=1)
            noise = F.normalize(torch.randn(1, 2, WIDTH, generator=g), dim=-1)
            extra_noise = F.normalize(torch.randn(2, 2, WIDTH, generator=g), dim=-1)
            source_noise = F.normalize(torch.randn(1, 2, WIDTH, generator=g), dim=-1)
            observed_source = chart + .5 * source_noise
            estimated_direction = F.normalize(observed_source[:, :1] - observed_source[:, 1:], dim=-1)
            for name, model in models.items():
                source = model.prefill(key, labels, chart)
                predicted = model.logits(source).argmax(-1)
                counts = results[name]
                counts["pairs"] += 1
                counts["both_exact"] += int(predicted.eq(labels).all())
                counts["fields_exact"] += int(predicted.eq(labels).sum())
                counts["same_answer"] += int(predicted[0, 0] == predicted[0, 1])
                counts["address_distance_sum"] += float((source.address[0, 0] - source.address[0, 1]).norm())
                for scale in (.25, .5, 1.0, 2.0, 4.0):
                    noisy_chart = chart + scale * noise
                    signed = (noisy_chart * chart).sum(-1)
                    flipped = bool((signed <= 0).any())
                    queries = model.encode(key, noisy_chart)
                    shifted = logits(model, source, queries[0], torch.zeros_like(source.recurrent[0])).argmax(-1)
                    counts[f"noise_{scale}_both_exact"] += int(shifted.eq(labels[0]).all())
                    counts[f"noise_{scale}_sign_flip_pairs"] += int(flipped)
                    counts[f"noise_{scale}_fail_without_sign_flip"] += int(
                        not flipped and not shifted.eq(labels[0]).all())
                    projected = (noisy_chart * direction).sum(-1, keepdim=True) * direction
                    queries = model.encode(key, projected)
                    corrected = logits(model, source, queries[0], torch.zeros_like(source.recurrent[0])).argmax(-1)
                    counts[f"oracle_projection_{scale}_both_exact"] += int(corrected.eq(labels[0]).all())
                    normalized = (noisy_chart * direction).sum(-1, keepdim=True).sign() * direction
                    queries = model.encode(key, normalized)
                    normalized_read = logits(model, source, queries[0], torch.zeros_like(source.recurrent[0])).argmax(-1)
                    counts[f"normalized_{scale}_both_exact"] += int(normalized_read.eq(labels[0]).all())
                    counts[f"normalized_{scale}_fail_without_sign_flip"] += int(
                        not flipped and not normalized_read.eq(labels[0]).all())
                    if scale == 4.0:
                        samples = torch.cat((noise, extra_noise), dim=0)
                        projections = ((chart + scale * samples) * direction).sum(-1)
                        majority = projections.sign().sum(0).sign()[None, :, None] * direction
                        majority_queries = model.encode(key, majority)
                        majority_read = logits(model, source, majority_queries[0],
                                               torch.zeros_like(source.recurrent[0])).argmax(-1)
                        counts["three_observations_both_exact"] += int(majority_read.eq(labels[0]).all())
                        correlated = F.normalize(.8 * noise + .6 * extra_noise, dim=-1)
                        shared_samples = torch.cat((noise, correlated), dim=0)
                        shared_projections = ((chart + scale * shared_samples) * direction).sum(-1)
                        shared_majority = shared_projections.sign().sum(0).sign()[None, :, None] * direction
                        shared_queries = model.encode(key, shared_majority)
                        shared_read = logits(model, source, shared_queries[0],
                                             torch.zeros_like(source.recurrent[0])).argmax(-1)
                        counts["correlated_observations_both_exact"] += int(shared_read.eq(labels[0]).all())
                        estimated_projections = ((chart + scale * samples) * estimated_direction).sum(-1)
                        estimated_chart = estimated_projections.sign().sum(0).sign()[None, :, None] * estimated_direction
                        estimated_queries = model.encode(key, estimated_chart)
                        estimated_read = logits(model, source, estimated_queries[0],
                                               torch.zeros_like(source.recurrent[0])).argmax(-1)
                        counts["estimated_axis_three_both_exact"] += int(estimated_read.eq(labels[0]).all())
    return {"checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "results": results,
            "scope": "two equal keys, distinct labels, opposing synthetic scope directions"}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + "\n", encoding="utf8")
