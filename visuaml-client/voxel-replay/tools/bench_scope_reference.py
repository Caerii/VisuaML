"""Test a stable reference for separating additive bias from axis change."""
import argparse
from hashlib import sha256
import json
from math import cos, radians, sin
from pathlib import Path

import torch
from torch.nn import functional as F


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(975319)
    n, width = 2048, 16
    def unit(*shape):
        return F.normalize(torch.randn(*shape, width, generator=g), dim=-1)
    axis, reference = unit(n), unit(n)
    direction = unit(n)
    direction = F.normalize(direction - (direction * axis).sum(-1, keepdim=True) * axis, dim=-1)
    ref_direction = unit(n)
    ref_direction = F.normalize(ref_direction - (ref_direction * reference).sum(-1, keepdim=True) * reference, dim=-1)
    old_noise, new_noise = .5 * unit(n, 64), .5 * unit(n, 64)
    old_ref_noise, new_ref_noise = .5 * unit(n, 32), .5 * unit(n, 32)
    bias = .25 * unit(n)

    def measurement(angle, bias_scale, ref_coupling, ref_angle, use_reference):
        shifted = cos(radians(angle)) * axis + sin(radians(angle)) * direction
        count = 32 if use_reference else 64
        old_target = axis + old_noise[:, :count].mean(1)
        new_target = shifted + new_noise[:, :count].mean(1) + bias_scale * bias
        delta = new_target - old_target
        if use_reference:
            shifted_ref = cos(radians(ref_angle)) * reference + sin(radians(ref_angle)) * ref_direction
            old_ref = reference + old_ref_noise.mean(1)
            new_ref = shifted_ref + new_ref_noise.mean(1) + bias_scale * ref_coupling * bias
            delta = delta - (new_ref - old_ref)
        return delta.square().sum(-1)

    results = {}
    for use_reference in (False, True):
        name = 'with_reference' if use_reference else 'target_only_equal_labels'
        threshold = torch.quantile(measurement(0, 0, 1, 0, use_reference)[:n // 2], .95)
        outcomes = {}
        for label, bias_scale, coupling, ref_angle in [
            ('clean', 0, 1, 0), ('shared_bias', 1, 1, 0),
            ('half_coupled_bias', 1, .5, 0), ('uncoupled_bias', 1, 0, 0),
            ('reference_drift_10deg', 1, 1, 10),
        ]:
            outcomes[label] = {
                'false_alarms': int((measurement(0, bias_scale, coupling, ref_angle, use_reference)[n // 2:] > threshold).sum()),
                'ten_degree_detections': int((measurement(10, bias_scale, coupling, ref_angle, use_reference)[n // 2:] > threshold).sum()),
            }
        results[name] = {'threshold': float(threshold), 'heldout': outcomes}
    return {'seed': 975319, 'trials': n, 'heldout': n // 2, 'dimension': width,
            'noise_magnitude': .5, 'bias_magnitude': .25,
            'labeled_pairs_per_timepoint_per_method': 32,
            'reference_allocation_target_pairs': 16, 'reference_allocation_reference_pairs': 16,
            'results': results, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + '\n', encoding='utf8')
