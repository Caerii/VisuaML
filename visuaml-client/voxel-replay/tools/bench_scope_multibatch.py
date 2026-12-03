"""Compare independent-batch and pooled uncertainty for synthetic scope drift."""
from hashlib import sha256
import json
from math import cos, radians, sin
from pathlib import Path

import torch
from torch.nn import functional as F


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(128341)
    n, width, batches, pairs = 2048, 16, 4, 4
    axis = F.normalize(torch.randn(n, width, generator=g), dim=-1)
    orth = torch.randn(n, width, generator=g)
    orth = F.normalize(orth - (orth * axis).sum(-1, keepdim=True) * axis, dim=-1)
    def noise(shape):
        return F.normalize(torch.randn(*shape, width, generator=g), dim=-1)
    old_noise = noise((n, batches, pairs * 2))
    new_noise = noise((n, batches, pairs * 2))
    batch_bias = noise((n, batches, 1))
    common_bias = noise((n, 1, 1))
    old = axis[:, None, None, :] + .5 * old_noise

    def score(new, grouping):
        a, b = old.mean((1, 2)), new.mean((1, 2))
        discrepancy = 1 - (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(-1)
        if grouping == 'batches':
            av, bv = old.mean(2), new.mean(2)
            denom = (av.var(1, unbiased=True) + bv.var(1, unbiased=True)).sum(-1) / batches
        else:
            av, bv = old.flatten(1, 2), new.flatten(1, 2)
            denom = (av.var(1, unbiased=True) + bv.var(1, unbiased=True)).sum(-1) / (batches * pairs * 2)
        return discrepancy / denom.clamp_min(1e-12)

    conditions = {}
    for bias_name, bias in [('none', 0), ('independent', .25 * batch_bias), ('common', .25 * common_bias)]:
        for angle in (0, 10, 20):
            shifted = cos(radians(angle)) * axis + sin(radians(angle)) * orth
            conditions[f'{bias_name}:{angle}'] = shifted[:, None, None, :] + .5 * new_noise + bias
    results = {}
    for method in ('pooled', 'batches'):
        threshold = float(torch.quantile(score(conditions['none:0'], method)[:n // 2], .95))
        results[method] = {'threshold': threshold, 'heldout': {
            name: int((score(values, method)[n // 2:] > threshold).sum())
            for name, values in conditions.items()}}
    return {'seed': 128341, 'trials': n, 'heldout_per_condition': n // 2,
            'dimension': width, 'noise_magnitude': .5, 'bias_magnitude': .25,
            'batches_per_estimate': batches, 'labeled_pairs_per_batch': pairs,
            'results': results, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + '\n', encoding='utf8')
