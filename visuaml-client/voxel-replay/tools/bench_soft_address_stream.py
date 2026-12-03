"""Test partial nuisance suppression on versioned fast-weight streams."""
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

SEED_OFFSET = 16158473
RANK = 4


def in_subspace(noise, basis, magnitude=None):
    scale = noise.norm(dim=-1, keepdim=True) if magnitude is None else magnitude
    return F.normalize((noise @ basis) @ basis.T, dim=-1) * scale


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
    methods = ('raw', 'soft25', 'soft50', 'soft75', 'soft100', 'random', 'rebuild', 'retrieval')
    names = tuple(f'{method}_{shift}' for method in methods for shift in ('ordinary', 'known', 'novel'))
    totals = {name: Counter() for name in names}; per_seed = []
    try:
        for seed in SEEDS:
            model = HybridMemory().eval(); model.load_state_dict(weights[f'{seed}:cross_context'])
            rng = torch.Generator().manual_seed(seed + SEED_OFFSET)
            frame = torch.linalg.qr(torch.randn(16, 16, generator=rng)).Q
            basis, novel_basis = frame[:, :RANK], frame[:, RANK:2*RANK]
            train_keys = torch.arange(16).repeat_interleave(64).view(-1, 1)
            noise_a = in_subspace(torch.randn(len(train_keys), 1, 16, generator=rng), basis, .65)
            noise_b = in_subspace(torch.randn(len(train_keys), 1, 16, generator=rng), basis, .65)
            original_encode = model.encode
            difference = (original_encode(train_keys, noise_a) - original_encode(train_keys, noise_b)).squeeze(1)
            _, _, vh = torch.linalg.svd(difference, full_matrices=False)
            learned_basis = vh[:RANK].T
            random_basis = torch.linalg.qr(torch.randn(16, RANK, generator=rng)).Q
            nuisance_projector = learned_basis @ learned_basis.T
            projections = {'raw': torch.eye(16), 'random': torch.eye(16) - random_basis @ random_basis.T}
            for percentage in (25, 50, 75, 100):
                projections[f'soft{percentage}'] = torch.eye(16) - (percentage / 100) * nuisance_projector
            group = {name: Counter() for name in names}
            for trial in range(protected.STREAMS):
                item = episode(rng, protected.RECORDS, .65, batch=1)
                item.keys = (torch.randperm(16, generator=rng)[:protected.RECORDS] + 16).view(1, -1)
                item.chart_a = in_subspace(item.chart_a, basis)
                initial, events, store = stream.fixture(item, rng)
                ordinary_events, known_events, novel_events = [], [], []
                for slot, wanted, noise, rejected, tick in events:
                    ordinary = in_subspace(noise, basis)
                    known = ordinary.clone(); novel = ordinary.clone()
                    magnitudes = torch.tensor([2., 3., 4.])[:, None, None]
                    known[1:] = in_subspace(noise[1:], basis, magnitudes)
                    novel[1:] = in_subspace(noise[1:], novel_basis, magnitudes)
                    ordinary_events.append((slot, wanted, ordinary, rejected, tick))
                    known_events.append((slot, wanted, known, rejected, tick))
                    novel_events.append((slot, wanted, novel, rejected, tick))
                additions = [in_subspace(extra_views(item, rng), basis) for _ in events]
                for name in names[trial % len(names):] + names[:trial % len(names)]:
                    event_index = [0]
                    method, shift = name.rsplit('_', 1)
                    projection = projections.get(method, projections['raw'])
                    model.encode = lambda keys, chart: F.normalize(original_encode(keys, chart) @ projection, dim=-1)

                    def proposal(model, source, offset, slot, wanted, calibration, counts):
                        i = event_index[0]; event_index[0] += 1
                        started = perf_counter()
                        more = model.encode(item.keys.expand(3, -1), additions[i])
                        counts['extra_view_encoding_seconds'] += perf_counter() - started
                        counts['extra_view_encodings'] += 3
                        return old_patch(model, source, offset, slot, wanted,
                                         torch.cat((calibration, more)), counts)

                    stream.patch = proposal
                    policy = 'repair_rebuild' if method not in ('rebuild', 'retrieval') else method
                    chosen_events = {'ordinary': ordinary_events, 'known': known_events, 'novel': novel_events}[shift]
                    row = stream.read_stream(model, item, initial, chosen_events, store, policy)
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
                    if any(group[f'{method}_ordinary'][field] != group[f'{method}_{shift}'][field] for shift in ('known', 'novel')):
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
            'projection_train_key_ids': list(range(16)), 'evaluation_key_ids': list(range(16, 32)),
            'nuisance_rank': RANK, 'paired_views': 1024,
            'aggregate': {k: dict(v) for k, v in totals.items()}, 'per_seed': per_seed}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path); parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2, allow_nan=False) + '\n', encoding='utf8')
