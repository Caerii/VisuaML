"""Test retrying all edit doses against additional verification views."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

import bench_hybrid_long_version_stream as stream
import bench_margin_hybrid_stream as margin
import bench_protected_hybrid_stream as protected
from bench_hybrid_refinement_gate import logits
from train_hybrid_editable_memory import SEEDS, HybridMemory, episode

SEED_OFFSET = 11268347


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
    names = ('rank_one', 'margin_check_four', 'margin_retry_four', 'margin_fit_four', 'rebuild', 'retrieval')
    totals = {name: Counter() for name in names}; per_seed = []
    try:
        for seed in SEEDS:
            model = HybridMemory().eval(); model.load_state_dict(weights[f'{seed}:cross_context'])
            rng = torch.Generator().manual_seed(seed + SEED_OFFSET)
            group = {name: Counter() for name in names}
            for trial in range(protected.STREAMS):
                item = episode(rng, protected.RECORDS, .65, batch=1)
                initial, events, store = stream.fixture(item, rng)
                additions = [extra_views(item, rng) for _ in events]
                for name in names[trial % len(names):] + names[:trial % len(names)]:
                    event_index = [0]

                    def proposal(model, source, offset, slot, wanted, calibration, counts):
                        i = event_index[0]; event_index[0] += 1
                        if name == 'rank_one':
                            return old_patch(model, source, offset, slot, wanted, calibration, counts)
                        started = perf_counter()
                        more = model.encode(item.keys.expand(3, -1), additions[i])
                        counts['extra_view_encoding_seconds'] += perf_counter() - started
                        counts['extra_view_encodings'] += 3
                        if name == 'margin_fit_four':
                            return margin.margin_patch(model, source, offset, slot, wanted,
                                                       torch.cat((calibration, more)), counts)
                        if name == 'margin_retry_four':
                            return margin.margin_patch(model, source, offset, slot, wanted,
                                                       calibration, counts, verification=more)
                        candidate = margin.margin_patch(model, source, offset, slot, wanted, calibration, counts)
                        if candidate is not None:
                            counts['verification_reads'] += 3 * protected.RECORDS
                            counts['extra_verifications'] += 1
                            if not bool(logits(model, source, more, candidate[0]).argmax(-1).eq(wanted).all()):
                                counts['extra_verification_rejections'] += 1
                                return None
                        return candidate

                    stream.patch = proposal
                    policy = 'repair_rebuild' if name not in ('rebuild', 'retrieval') else name
                    row = stream.read_stream(model, item, initial, events, store, policy)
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
            print(f'Completed checkpoint {seed}', flush=True)
    finally:
        stream.patch, stream.WRITES, stream.TOUCHED = old_patch, old_writes, old_touched
    return {'checkpoint_sha256': sha256(checkpoint.read_bytes()).hexdigest(),
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'margin_sha256': sha256(Path(margin.__file__).read_bytes()).hexdigest(),
            'stream_sha256': sha256(Path(stream.__file__).read_bytes()).hexdigest(),
            'torch': torch.__version__, 'device': 'cpu', 'seed_offset': SEED_OFFSET,
            'seeds': SEEDS, 'streams_per_seed': protected.STREAMS, 'writes': protected.WRITES,
            'additional_calibration_views': 3, 'held_out_views': 3,
            'aggregate': {k: dict(v) for k, v in totals.items()}, 'per_seed': per_seed}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path); parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2, allow_nan=False) + '\n', encoding='utf8')
