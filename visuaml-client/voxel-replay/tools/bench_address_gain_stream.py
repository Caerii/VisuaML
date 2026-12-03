"""Intervene on nuisance gain and measure fast-weight recall under shifts."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

import bench_hybrid_long_version_stream as stream
import bench_protected_hybrid_stream as protected
from train_hybrid_editable_memory import SEEDS, HybridMemory, episode

SEED_OFFSET = 14176621


def extra_views(item, generator):
    """Three calibration views, generated independently of held-out views."""
    noise = torch.randn(3, protected.RECORDS, item.chart_a.shape[-1], generator=generator)
    return F.normalize(noise, dim=-1) * torch.tensor([.65, 1.25, 1.60])[:, None, None]


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(1)
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    old_patch, old_writes, old_touched = stream.patch, stream.WRITES, stream.TOUCHED
    stream.WRITES, stream.TOUCHED = protected.WRITES, protected.TOUCHED
    methods = ('edit1', 'edit05', 'edit025', 'edit0', 'rebuild1', 'rebuild05', 'rebuild025', 'rebuild0', 'retrieval1')
    names = tuple(f'{method}_{shift}' for method in methods for shift in ('ordinary', 'strong'))
    totals = {name: Counter() for name in names}; per_seed = []
    try:
        for seed in SEEDS:
            model = HybridMemory().eval(); model.load_state_dict(weights[f'{seed}:cross_context'])
            original_gain = float(F.softplus(model.nuisance))
            rng = torch.Generator().manual_seed(seed + SEED_OFFSET)
            group = {name: Counter() for name in names}
            for trial in range(protected.STREAMS):
                item = episode(rng, protected.RECORDS, .65, batch=1)
                initial, events, store = stream.fixture(item, rng)
                shifted_events = []
                for slot, wanted, noise, rejected, tick in events:
                    shifted = noise.clone()
                    shifted[1:] = F.normalize(noise[1:], dim=-1) * torch.tensor([2., 3., 4.])[:, None, None]
                    shifted_events.append((slot, wanted, shifted, rejected, tick))
                additions = [extra_views(item, rng) for _ in events]
                for name in names[trial % len(names):] + names[:trial % len(names)]:
                    event_index = [0]
                    method, shift = name.rsplit('_', 1)
                    factor = {'1': 1., '05': .5, '025': .25, '0': 0.}[method.removeprefix('edit').removeprefix('rebuild').removeprefix('retrieval')]
                    if factor == 1.:
                        model.nuisance.copy_(weights[f'{seed}:cross_context']['nuisance'])
                    else:
                        gain = original_gain * factor
                        model.nuisance.fill_(float(torch.log(torch.expm1(torch.tensor(gain)))) if gain > 0 else -100.)

                    def proposal(model, source, offset, slot, wanted, calibration, counts):
                        i = event_index[0]; event_index[0] += 1
                        started = perf_counter()
                        more = model.encode(item.keys.expand(3, -1), additions[i])
                        counts['extra_view_encoding_seconds'] += perf_counter() - started
                        counts['extra_view_encodings'] += 3
                        return old_patch(model, source, offset, slot, wanted,
                                         torch.cat((calibration, more)), counts)

                    stream.patch = proposal
                    policy = 'repair_rebuild' if method.startswith('edit') else ('rebuild' if method.startswith('rebuild') else 'retrieval')
                    row = stream.read_stream(model, item, initial, shifted_events if shift == 'strong' else events, store, policy)
                    for field in ('max_offset_norm', 'max_guard_error'):
                        group[name][field] = max(group[name][field], row.pop(field, 0.))
                    group[name].update(row)
            for name, counts in group.items():
                per_seed.append({'seed': seed, 'policy': name, **dict(counts)})
                for key, value in counts.items():
                    if key in ('max_offset_norm', 'max_guard_error'):
                        totals[name][key] = max(totals[name][key], value)
                    else:
                        totals[name][key] += value
            for method in methods:
                for field in ('prefills', 'committed_latent', 'failed_patch'):
                    if group[f'{method}_ordinary'][field] != group[f'{method}_strong'][field]:
                        raise AssertionError('Held-out shift changed the write trajectory')
            print(f'Completed checkpoint {seed}', flush=True)
    finally:
        stream.patch, stream.WRITES, stream.TOUCHED = old_patch, old_writes, old_touched
    return {'checkpoint_sha256': sha256(checkpoint.read_bytes()).hexdigest(),
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'stream_sha256': sha256(Path(stream.__file__).read_bytes()).hexdigest(),
            'torch': torch.__version__, 'device': 'cpu', 'seed_offset': SEED_OFFSET,
            'seeds': SEEDS, 'streams_per_seed': protected.STREAMS, 'writes': protected.WRITES,
            'additional_calibration_views': 3, 'held_out_views': 3,
            'ordinary_magnitudes': [.65, 1.25, 1.60], 'strong_magnitudes': [2., 3., 4.],
            'aggregate': {k: dict(v) for k, v in totals.items()}, 'per_seed': per_seed}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path); parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2, allow_nan=False) + '\n', encoding='utf8')
