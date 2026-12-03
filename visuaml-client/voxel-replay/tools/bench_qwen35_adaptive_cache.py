"""Evaluate partial replay with full-recapture fallback on mixed updates."""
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

LENGTH, BOUNDARY, LR = 64, 20, .0001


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
               ('early_16', text.layers[16].linear_attn.in_proj_qkv.weight)]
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
        start = time.perf_counter(); full(); plain_prefill = time.perf_counter()-start
        start = time.perf_counter(); adaptive = AdaptivePartialPrefill(model, ids, BOUNDARY); capture = time.perf_counter()-start
        adaptive.rebuild()
    rows = []
    for n, (name, parameter) in enumerate(updates):
        for p in model.parameters():
            p.requires_grad_(False)
        parameter.requires_grad_(True)
        optimizer = torch.optim.Adam([parameter], lr=LR, foreach=False)
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        loss.backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            times, caches, action = {}, {}, None
            for arm in (('adaptive', 'full') if n % 2 == 0 else ('full', 'adaptive')):
                start = time.perf_counter()
                if arm == 'adaptive':
                    action, caches[arm] = adaptive.rebuild()
                else:
                    caches[arm] = full()
                times[arm] = time.perf_counter()-start
            gap = cache_gap(caches['adaptive'], caches['full'])
            a, b = decode(deepcopy(caches['adaptive'])), decode(deepcopy(caches['full']))
            rows.append({'update': n+1, 'parameter': name, 'action': action, 'seconds': times,
                         'max_cache_abs_gap': gap,
                         'max_decode_logit_gap': max(float((x-y).abs().max()) for x,y in zip(a,b)),
                         'all_greedy_tokens_agree': all(x.argmax() == y.argmax() for x,y in zip(a,b)),
                         'training_loss': float(loss.detach())})
        print(f'Adaptive cache update {n+1}/{len(updates)}: {name} -> {action}', flush=True)
    # Deliberately bypass the version-only contract and record the failure.
    upstream = text.layers[0].linear_attn.in_proj_qkv.weight
    counter = upstream._version
    upstream.data.add_(.0001)
    with torch.no_grad():
        bypass_action, bypassed = adaptive.rebuild()
        fresh = full()
        bypass_gap = cache_gap(bypassed, fresh)
        stale_logits, fresh_logits = decode(bypassed), decode(fresh)
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'prefix_tokens': LENGTH, 'boundary_layer': BOUNDARY,
            'activation_bytes': adaptive.activation_bytes, 'updates': len(updates), 'learning_rate': LR,
            'initial_plain_prefill_seconds': plain_prefill, 'initial_capture_prefill_seconds': capture,
            'adaptive_total_seconds': capture + sum(row['seconds']['adaptive'] for row in rows),
            'full_total_seconds': plain_prefill + sum(row['seconds']['full'] for row in rows),
            'timing_scope': 'initial prefill and four rebuilds; excludes training, verification, decode, tokenization and storage',
            'bypass': {'version_unchanged': upstream._version == counter, 'action': bypass_action,
                       'max_cache_abs_gap': bypass_gap,
                       'max_decode_logit_gap': max(float((a-b).abs().max()) for a,b in zip(stale_logits, fresh_logits)),
                       'all_greedy_tokens_agree': all(a.argmax() == b.argmax() for a,b in zip(stale_logits, fresh_logits))},
            'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'adaptive_helper_sha256': sha256(Path(__file__).with_name('qwen35_adaptive_cache.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
