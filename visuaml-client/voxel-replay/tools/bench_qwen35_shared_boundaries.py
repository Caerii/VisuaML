"""Compare independent and shared multi-boundary cache storage."""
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
from bench_qwen35_multiboundary import BOUNDARIES, LENGTH, LR, unique_cache_bytes
from qwen35_multiboundary_cache import MultiBoundaryPrefill
from qwen35_shared_boundary_cache import SharedMultiBoundaryPrefill


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32,
                                                              local_files_only=True).eval()
    text = model.model.language_model
    all_ids = tok(TEXT, add_special_tokens=False).input_ids
    ids, suffix = torch.tensor([all_ids[:LENGTH]]), all_ids[LENGTH:LENGTH+3]
    updates = [('late_20', text.layers[20].linear_attn.out_proj.weight),
               ('early_8', text.layers[8].linear_attn.in_proj_qkv.weight),
               ('late_20', text.layers[20].linear_attn.out_proj.weight),
               ('early_16', text.layers[16].linear_attn.in_proj_qkv.weight),
               ('early_0', text.layers[0].linear_attn.in_proj_qkv.weight)]
    def full():
        return model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
    def gap(a, b):
        maximum = 0.
        for left, right in zip(a.layers, b.layers):
            for field in ('recurrent_states', 'conv_states', 'keys', 'values'):
                x, y = getattr(left, field, None), getattr(right, field, None)
                if x is None and y is None:
                    continue
                if x is None or y is None or x.shape != y.shape:
                    raise ValueError(f'cache mismatch: {field}')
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
        start = time.perf_counter(); separate = MultiBoundaryPrefill(model, ids, BOUNDARIES); init_separate = time.perf_counter()-start
        start = time.perf_counter(); shared = SharedMultiBoundaryPrefill(model, ids, BOUNDARIES); init_shared = time.perf_counter()-start
        separate.rebuild(); shared.rebuild()
    rows = []
    for n, (name, parameter) in enumerate(updates):
        for p in model.parameters():
            p.requires_grad_(False)
        parameter.requires_grad_(True)
        optimizer = torch.optim.Adam([parameter], lr=LR, foreach=False)
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        loss.backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            caches, times, actions = {}, {}, {}
            order = ('separate', 'shared', 'full')
            order = order[n % len(order):] + order[:n % len(order)]
            for arm in order:
                start = time.perf_counter()
                if arm == 'full':
                    caches[arm] = full()
                else:
                    action, boundary, caches[arm] = (separate if arm == 'separate' else shared).rebuild()
                    actions[arm] = {'action': action, 'boundary': boundary}
                times[arm] = time.perf_counter()-start
            gaps = {arm: gap(caches[arm], caches['full']) for arm in ('separate', 'shared')}
            logits = {arm: decode(deepcopy(cache)) for arm, cache in caches.items()}
            logit_gaps = {arm: max(float((x-y).abs().max()) for x,y in zip(logits[arm], logits['full']))
                          for arm in ('separate', 'shared')}
            agreements = {arm: all(x.argmax() == y.argmax() for x,y in zip(logits[arm], logits['full']))
                          for arm in ('separate', 'shared')}
            rows.append({'update': n+1, 'parameter': name, 'actions': actions, 'seconds': times,
                         'max_cache_gaps': gaps, 'max_logit_gaps': logit_gaps, 'greedy_agreement': agreements,
                         'cache_storage_bytes': {'separate': unique_cache_bytes(separate._snapshots.values()),
                                                 'shared': unique_cache_bytes(shared._snapshots.values())},
                         'training_loss': float(loss.detach())})
        print(f'Shared boundary update {n+1}/{len(updates)}: {name}', flush=True)
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'prefix_tokens': LENGTH, 'boundaries': BOUNDARIES,
            'activation_bytes': {'separate': separate.activation_bytes, 'shared': shared.activation_bytes},
            'initial_prefill_seconds': {'separate': init_separate, 'shared': init_shared, 'full': init_full},
            'lifecycle_seconds': {arm: init + sum(row['seconds'][arm] for row in rows)
                                  for arm, init in (('separate', init_separate), ('shared', init_shared), ('full', init_full))},
            'timing_scope': 'initial prefill and five rebuilds; excludes training, verification, decode, tokenization, storage and authenticated checks',
            'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'helper_sha256': sha256(Path(__file__).with_name('qwen35_shared_boundary_cache.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
