"""Joint state migration across Qwen3.5 layers and unseen conversation prefixes."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_recurrent_permutation_adam import LR, step

TRAIN = 'The archive code is red moon.'
CASES = (('A botanist opened the old greenhouse before sunrise.', ' The'),
         ('The aircraft approached the runway through heavy rain.', ' After'))


def run(checkpoint, layer_index):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    native = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()

    def layer(model):
        return model.model.language_model.layers[layer_index].linear_attn

    def params(model):
        return (layer(model).in_proj_qkv.weight, layer(model).conv1d.weight)

    def enable(model):
        for p in model.parameters():
            p.requires_grad_(False)
        for p in params(model):
            p.requires_grad_(True)

    enable(native)
    native_opt = torch.optim.Adam(params(native), lr=LR, foreach=False)
    train = tok(TRAIN, return_tensors='pt', add_special_tokens=False).input_ids
    warmup = step(native, native_opt, train)
    current = layer(native)
    width, heads = current.head_k_dim, current.num_k_heads
    if heads != current.num_v_heads:
        raise ValueError('requires equal key and value heads')
    reverse = torch.arange(width-1, -1, -1)
    perm = (torch.arange(heads)[:, None] * width + reverse).flatten()
    indices = torch.cat((perm, current.key_dim+perm,
                         torch.arange(2*current.key_dim, 2*current.key_dim+current.value_dim)))
    models = {'native': native, 'migrated': deepcopy(native), 'stale_optimizer': deepcopy(native)}
    opts = {'native': native_opt}
    for name in ('migrated', 'stale_optimizer'):
        enable(models[name])
        with torch.no_grad():
            for p in params(models[name]):
                p.copy_(p[indices])
        opt = torch.optim.Adam(params(models[name]), lr=LR, foreach=False)
        for a, b in zip(params(native), params(models[name]), strict=True):
            state = deepcopy(native_opt.state[a])
            if name == 'migrated':
                for key in ('exp_avg', 'exp_avg_sq'):
                    state[key] = state[key][indices].clone()
            opt.state[b] = state
        opts[name] = opt

    @torch.no_grad()
    def prefill(model, ids):
        return model(input_ids=ids, use_cache=True).past_key_values

    @torch.no_grad()
    def migrate(cache):
        result = deepcopy(cache)
        result.layers[layer_index].recurrent_states = result.layers[layer_index].recurrent_states[:, :, reverse, :].clone()
        result.layers[layer_index].conv_states = result.layers[layer_index].conv_states[:, indices, :].clone()
        return result

    @torch.no_grad()
    def decode(model, cache, token):
        return model(input_ids=token, past_key_values=deepcopy(cache), use_cache=True).logits.float()

    def gap(a, b):
        return float((a-b).abs().max())

    items = []
    for text, suffix in CASES:
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
        token = tok(suffix, return_tensors='pt', add_special_tokens=False).input_ids
        old = prefill(native, ids)
        translated = migrate(old)
        base = decode(native, old, token)
        before = {'translated_gap': gap(base, decode(models['migrated'], translated, token)),
                  'untranslated_gap': gap(base, decode(models['migrated'], old, token)),
                  'rebuilt_gap': gap(base, decode(models['migrated'], prefill(models['migrated'], ids), token))}
        # Timing is a small CPU pilot, not an end-to-end or concurrent benchmark.
        elapsed = {'translate': [], 'prefill': []}
        for rep in range(4):
            for arm in (('translate', 'prefill') if rep % 2 == 0 else ('prefill', 'translate')):
                start = perf_counter()
                migrate(old) if arm == 'translate' else prefill(models['migrated'], ids)
                if rep:
                    elapsed[arm].append(perf_counter()-start)
        items.append({'prefix': text, 'continuation': suffix, 'token_count': ids.shape[1],
                      'before': before, 'translation_seconds': elapsed['translate'],
                      'prefill_seconds': elapsed['prefill'], '_ids': ids, '_token': token,
                      '_old': old, '_translated': translated})
        print(f'Layer {layer_index}, prefix {len(items)}/{len(CASES)}: {before}', flush=True)
    losses = {name: step(model, opts[name], train) for name, model in models.items()}
    for item in items:
        ids, token = item.pop('_ids'), item.pop('_token')
        old, translated = item.pop('_old'), item.pop('_translated')
        caches = {name: prefill(model, ids) for name, model in models.items()}
        base = decode(native, caches['native'], token)
        current_logits = decode(models['migrated'], caches['migrated'], token)
        item['after'] = {'translated_model_rebuilt_gap': gap(base, current_logits),
                         'stale_optimizer_rebuilt_gap': gap(base, decode(models['stale_optimizer'], caches['stale_optimizer'], token)),
                         'native_old_cache_vs_rebuilt': gap(base, decode(native, old, token)),
                         'translated_old_cache_vs_rebuilt': gap(current_logits, decode(models['migrated'], translated, token))}
        print(f'Layer {layer_index}, post-update: {item["after"]}', flush=True)
    return {'checkpoint': str(checkpoint), 'layer': layer_index, 'key_heads': heads, 'head_width': width,
            'torch': torch.__version__, 'transformers': transformers.__version__, 'device': 'cpu', 'dtype': 'float32',
            'train': TRAIN, 'warmup_loss': warmup, 'after_one_update_losses': losses, 'cases': items,
            'timing_note': 'one warmup and three alternating-order measurements; excludes decode, validation and setup',
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('layer', type=int)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint, args.layer), indent=2) + '\n', encoding='utf-8')
