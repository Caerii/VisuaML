"""Measure detector failure as batch biases acquire a shared component."""
import argparse
from hashlib import sha256
import json
from math import cos, radians, sin, sqrt
from pathlib import Path

import torch
from torch.nn import functional as F


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(428003)
    n, width, batches, observations = 2048, 16, 4, 8
    def directions(*shape):
        return F.normalize(torch.randn(*shape, width, generator=gen), dim=-1)
    axis = directions(n)
    perpendicular = directions(n)
    perpendicular = F.normalize(perpendicular - (perpendicular * axis).sum(-1, keepdim=True) * axis, dim=-1)
    old = axis[:, None, None, :] + .5 * directions(n, batches, observations)
    new_noise = .5 * directions(n, batches, observations)
    independent = directions(n, batches, 1)
    common = directions(n, 1, 1)
    def score(new):
        old_batch, new_batch = old.mean(2), new.mean(2)
        a, b = old_batch.mean(1), new_batch.mean(1)
        angle = 1 - (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(-1)
        variance = (old_batch.var(1, unbiased=True) + new_batch.var(1, unbiased=True)).sum(-1) / batches
        return angle / variance.clamp_min(1e-12)
    stable_unbiased = score(axis[:, None, None, :] + new_noise)
    fixed_threshold = torch.quantile(stable_unbiased[:n // 2], .95)
    results = {}
    for shared_fraction in (0., .1, .25, .5, .75, 1.):
        # This is a mixture coefficient, not an empirical correlation estimate.
        bias = .25 * (sqrt(shared_fraction) * common + sqrt(1 - shared_fraction) * independent)
        stable = score(axis[:, None, None, :] + new_noise + bias)
        shifted_axis = cos(radians(10)) * axis + sin(radians(10)) * perpendicular
        shifted = score(shifted_axis[:, None, None, :] + new_noise + bias)
        oracle_threshold = torch.quantile(stable[:n // 2], .95)
        results[str(shared_fraction)] = {
            'fixed_threshold_false_alarms': int((stable[n // 2:] > fixed_threshold).sum()),
            'fixed_threshold_detections': int((shifted[n // 2:] > fixed_threshold).sum()),
            'matched_calibration_threshold': float(oracle_threshold),
            'matched_calibration_false_alarms': int((stable[n // 2:] > oracle_threshold).sum()),
            'matched_calibration_detections': int((shifted[n // 2:] > oracle_threshold).sum()),
        }
    return {'seed': 428003, 'trials': n, 'heldout': n // 2, 'dimension': width,
            'batches': batches, 'labeled_pairs_per_batch': observations // 2,
            'noise_magnitude': .5, 'bias_scale': .25, 'angle_degrees': 10,
            'fixed_threshold': float(fixed_threshold), 'results': results,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + '\n', encoding='utf8')
