"""Measure a fixed cosine detector across independently sampled scope axes."""

from hashlib import sha256
import json
from math import cos, radians, sin
from pathlib import Path

import torch
from torch.nn import functional as F


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(7397201)
    trials, width = 2048, 16
    axis = F.normalize(torch.randn(trials, width, generator=g), dim=-1)
    other = torch.randn(trials, width, generator=g)
    other = F.normalize(other - (other * axis).sum(-1, keepdim=True) * axis, dim=-1)
    baseline_noise = F.normalize(torch.randn(trials, 16, 2, width, generator=g), dim=-1)
    update_noise = F.normalize(torch.randn(trials, 16, 2, width, generator=g), dim=-1)
    shared_noise = F.normalize(torch.randn(trials, 1, 1, width, generator=g), dim=-1)
    signs = torch.tensor([1., -1.])[None, None, :, None]
    outcomes, calibrated, noise_shift, noise_aware = {}, {}, {}, {}
    for pairs in (2, 4, 8, 16):
        old = F.normalize(((axis[:, None, None, :] * signs + .5 * baseline_noise) * signs)
                          [:, :pairs].mean((1, 2)), dim=-1)
        old_samples = (axis[:, None, None, :] * signs + .5 * baseline_noise).mul(signs)[:, :pairs].reshape(trials, -1, width)
        old_var = old_samples.var(dim=1, unbiased=True).sum(-1) / (2 * pairs)
        def standardized(samples):
            mean = samples.mean(1)
            direction = F.normalize(mean, dim=-1)
            variance = samples.var(dim=1, unbiased=True).sum(-1) / (2 * pairs)
            return (1 - (old * direction).sum(-1)) / (old_var + variance).clamp_min(1e-12)
        threshold = None
        adaptive_threshold = None
        for angle in (0, 10, 20, 30, 45):
            changed = cos(radians(angle)) * axis + sin(radians(angle)) * other
            new = F.normalize(((changed[:, None, None, :] * signs + .5 * update_noise) * signs)
                              [:, :pairs].mean((1, 2)), dim=-1)
            similarities = (old * new).sum(-1)
            samples = (changed[:, None, None, :] * signs + .5 * update_noise).mul(signs)[:, :pairs].reshape(trials, -1, width)
            scores = standardized(samples)
            if angle == 0:
                threshold = float(torch.quantile(similarities[:trials // 2], .05))
                calibrated[f"{pairs}:threshold"] = threshold
                adaptive_threshold = float(torch.quantile(scores[:trials // 2], .95))
                noise_aware[f"{pairs}:threshold"] = adaptive_threshold
                for magnitude in (.1, .25, .5):
                    # A common signed-direction bias is shared within the new
                    # batch. Its variance cannot be estimated within the batch.
                    biased = ((axis[:, None, None, :] * signs + .5 * update_noise) * signs
                              + magnitude * shared_noise)[:, :pairs].reshape(trials, -1, width)
                    noise_aware[f"{pairs}:shared_{magnitude}"] = int(
                        (standardized(biased)[trials // 2:] > adaptive_threshold).sum())
                for magnitude in (.25, .75, 1.0):
                    noisy = F.normalize(((axis[:, None, None, :] * signs + magnitude * update_noise) * signs)
                                        [:, :pairs].mean((1, 2)), dim=-1)
                    noise_shift[f"{pairs}:{magnitude}"] = int(
                        ((old * noisy).sum(-1)[trials // 2:] < threshold).sum())
                    samples_shift = (axis[:, None, None, :] * signs + magnitude * update_noise).mul(signs)[:, :pairs].reshape(trials, -1, width)
                    noise_aware[f"{pairs}:noise_{magnitude}"] = int(
                        (standardized(samples_shift)[trials // 2:] > adaptive_threshold).sum())
            calibrated[f"{pairs}:{angle}"] = int((similarities[trials // 2:] < threshold).sum())
            noise_aware[f"{pairs}:angle_{angle}"] = int((scores[trials // 2:] > adaptive_threshold).sum())
            detected = similarities < .95
            outcomes[f"{pairs}:{angle}"] = int(detected.sum())
    return {"seed": 7397201, "trials": trials, "dimension": width, "noise": .5,
            "cosine_threshold": .95, "detected": outcomes, "calibrated_heldout": calibrated,
            "stable_noise_shift_false_alarms": noise_shift,
            "noise_aware_heldout": noise_aware,
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf8")
