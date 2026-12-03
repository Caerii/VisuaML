"""Measure migrated live caches after an actual recurrent weight update."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_recurrent_permutation_adam import LR, TRAIN, enable, parameters, step

PREFIX = 'The archive code is red moon.'
SUFFIX = ' The code was'


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    native = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32,
                                                              local_files_only=True).eval()
    enable(native)
    optimizer = torch.optim.Adam(parameters(native), lr=LR, foreach=False)
    train_ids = tok(TRAIN, return_tensors='pt', add_special_tokens=False).input_ids
    prefix = tok(PREFIX, return_tensors='pt', add_special_tokens=False).input_ids
    suffix = tok(SUFFIX, add_special_tokens=False).input_ids
    warmup_loss = step(native, optimizer, train_ids)
    with torch.no_grad():
        original_cache = native(input_ids=prefix, use_cache=True).past_key_values
    migrated = deepcopy(native)
    enable(migrated)
    layer = native.model.language_model.layers[0].linear_attn
    width, heads, kd, vd = layer.head_k_dim, layer.num_k_heads, layer.key_dim, layer.value_dim
    if heads != layer.num_v_heads:
        raise ValueError('This check assumes equal key and value head counts')
    permutation = torch.arange(width - 1, -1, -1)
    hp = (torch.arange(heads)[:, None] * width + permutation).flatten()
    indices = torch.cat((hp, kd + hp, torch.arange(2 * kd, 2 * kd + vd)))
    with torch.no_grad():
        for p in parameters(migrated):
            p.copy_(p[indices])
    migrated_optimizer = torch.optim.Adam(parameters(migrated), lr=LR, foreach=False)
    for source, target in zip(parameters(native), parameters(migrated)):
        state = deepcopy(optimizer.state[source])
        state['exp_avg'] = state['exp_avg'][indices].clone()
        state['exp_avg_sq'] = state['exp_avg_sq'][indices].clone()
        migrated_optimizer.state[target] = state
    converted_cache = deepcopy(original_cache)
    converted_cache.layers[0].recurrent_states = converted_cache.layers[0].recurrent_states[:, :, permutation, :].clone()
    converted_cache.layers[0].conv_states = converted_cache.layers[0].conv_states[:, indices, :].clone()
    old_recurrent = original_cache.layers[0].recurrent_states.clone()
    train_losses = {'native': step(native, optimizer, train_ids),
                    'migrated': step(migrated, migrated_optimizer, train_ids)}
    with torch.no_grad():
        fresh_cache = native(input_ids=prefix, use_cache=True).past_key_values
        cache_change = float((old_recurrent - fresh_cache.layers[0].recurrent_states).abs().max())
        def decode(model, cache):
            outputs = []
            for token in suffix:
                out = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                outputs.append(out.logits[0, -1].float())
            return outputs
        stale_native = decode(native, deepcopy(original_cache))
        stale_migrated = decode(migrated, converted_cache)
        rebuilt_native = decode(native, fresh_cache)
    def gap(a, b):
        return max(float((x-y).abs().max()) for x,y in zip(a,b))
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'warmup_steps': 1, 'post_cache_weight_updates': 1,
            'train': TRAIN, 'prefix': PREFIX, 'suffix': SUFFIX, 'decode_steps': len(suffix),
            'warmup_loss': warmup_loss, 'train_losses': train_losses,
            'old_vs_rebuilt_recurrent_cache_max_abs': cache_change,
            'native_stale_vs_migrated_stale_logit_max_abs': gap(stale_native, stale_migrated),
            'native_stale_vs_native_rebuilt_logit_max_abs': gap(stale_native, rebuilt_native),
            'native_stale_vs_migrated_greedy_agree': all(x.argmax() == y.argmax() for x,y in zip(stale_native, stale_migrated)),
            'native_stale_vs_rebuilt_greedy_agree': all(x.argmax() == y.argmax() for x,y in zip(stale_native, rebuilt_native)),
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
