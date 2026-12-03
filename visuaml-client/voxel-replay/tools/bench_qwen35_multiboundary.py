"""Compare multi-boundary, single-boundary, and full cache rebuilding."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_cache_migration_cost import TEXT
from qwen35_adaptive_cache import AdaptivePartialPrefill
from qwen35_multiboundary_cache import MultiBoundaryPrefill

LENGTH, BOUNDARIES, LR = 64, (8, 16, 20), .0001


def unique_cache_bytes(snapshots):
    seen = {}
    for snapshot in snapshots:
        for layer in snapshot._cache.layers:
            for name in ('recurrent_states', 'conv_states', 'keys', 'values'):
                tensor = getattr(layer, name, None)
                if tensor is not None:
                    storage = tensor.untyped_storage()
                    seen[(storage.data_ptr(), storage.nbytes())] = storage.nbytes()
    return sum(seen.values())


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32,
                                                              local_files_only=True).eval()
    text = model.model.language_model
    ids_all = tok(TEXT, add_special_tokens=False).input_ids
    ids, suffix = torch.tensor([ids_all[:LENGTH]]), ids_all[LENGTH:LENGTH+3]
    updates = [('late_20', text.layers[20].linear_attn.out_proj.weight),
               ('early_8', text.layers[8].linear_attn.in_proj_qkv.weight),
               ('late_20', text.layers[20].linear_attn.out_proj.weight),
               ('early_16', text.layers[16].linear_attn.in_proj_qkv.weight),
               ('early_0', text.layers[0].linear_attn.in_proj_qkv.weight)]
    def full():
        return model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
    def cache_gap(a, b):
        maximum = 0.
        for left, right in zip(a.layers, b.layers):
            for field in ('recurrent_states', 'conv_states', 'keys', 'values'):
                x, y = getattr(left, field, None), getattr(right, field, None)
                if x is None and y is None:
                    continue
                if x is None or y is None or x.shape != y.shape:
                    raise ValueError(f'cache shape mismatch: {field}')
                maximum = max(maximum, float((x-y).abs().max()))
        return maximum
    def decode(cache):
        outputs = []
        for token in suffix:
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            outputs.append(out.logits.float())
        return outputs
    with torch.no_grad():
        full()
        start = time.perf_counter(); full(); init_full = time.perf_counter()-start
        start = time.perf_counter(); single = AdaptivePartialPrefill(model, ids, 20); init_single = time.perf_counter()-start
        start = time.perf_counter(); multi = MultiBoundaryPrefill(model, ids, BOUNDARIES); init_multi = time.perf_counter()-start
        single.rebuild(); multi.rebuild()
    rows = []
    for n, (name, parameter) in enumerate(updates):
        for p in model.parameters():
            p.requires_grad_(False)
        parameter.requires_grad_(True)
        optimizer = torch.optim.Adam([parameter], lr=LR, foreach=False)
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        loss.backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            times, caches = {}, {}
            order = ('single', 'multi', 'full')
            order = order[n % len(order):] + order[:n % len(order)]
            for arm in order:
                start = time.perf_counter()
                if arm == 'single':
                    single_action, caches[arm] = single.rebuild()
                elif arm == 'multi':
                    multi_action, selected, caches[arm] = multi.rebuild()
                else:
                    caches[arm] = full()
                times[arm] = time.perf_counter()-start
            gaps = {arm: cache_gap(caches[arm], caches['full']) for arm in ('single', 'multi')}
            logits = {arm: decode(deepcopy(cache)) for arm, cache in caches.items()}
            logit_gaps = {arm: max(float((a-b).abs().max()) for a,b in zip(logits[arm], logits['full']))
                          for arm in ('single', 'multi')}
            agreements = {arm: all(a.argmax() == b.argmax() for a,b in zip(logits[arm], logits['full']))
                          for arm in ('single', 'multi')}
            rows.append({'update': n+1, 'parameter': name, 'single_action': single_action,
                         'multi_action': multi_action, 'selected_boundary': selected, 'seconds': times,
                         'max_cache_gaps': gaps, 'max_logit_gaps': logit_gaps, 'greedy_agreement': agreements,
                         'single_cache_storage_bytes': unique_cache_bytes([single._snapshot]),
                         'multi_cache_storage_bytes': unique_cache_bytes(multi._snapshots.values()),
                         'training_loss': float(loss.detach())})
        print(f'Multi-boundary update {n+1}/{len(updates)}: {name} -> {multi_action} {selected}', flush=True)
    # The multi-boundary policy inherits the version-counter bypass.
    upstream = text.layers[0].linear_attn.in_proj_qkv.weight
    counter = upstream._version
    upstream.data.add_(.0001)
    with torch.no_grad():
        action, selected, reused = multi.rebuild()
        fresh = full()
        bypass_gap = cache_gap(reused, fresh)
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'prefix_tokens': LENGTH, 'boundaries': BOUNDARIES,
            'activation_bytes': {'single': single.activation_bytes, 'multi': multi.activation_bytes},
            'initial_prefill_seconds': {'single': init_single, 'multi': init_multi, 'full': init_full},
            'lifecycle_seconds': {arm: init + sum(row['seconds'][arm] for row in rows)
                                  for arm, init in (('single', init_single), ('multi', init_multi), ('full', init_full))},
            'timing_scope': 'initial prefill and five rebuilds; excludes training, verification, decode, tokenization, storage and authenticated checks',
            'bypass': {'version_unchanged': upstream._version == counter, 'action': action,
                       'selected_boundary': selected, 'max_cache_abs_gap': bypass_gap},
            'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'helper_sha256': sha256(Path(__file__).with_name('qwen35_multiboundary_cache.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
