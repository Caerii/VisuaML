"""Test simultaneous recurrent-cache and optimizer migration through training."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_recurrent_permutation_adam import enable, parameters, step, LR

TRAIN = 'The archive code is red moon.'
PREFIX = 'The small bird landed near the quiet river.'
NEXT = ' It'
HELDOUT = 'The scientist wrote the result in a notebook.'
AFTER = 2


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    native = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    enable(native)
    source_opt = torch.optim.Adam(parameters(native), lr=LR, foreach=False)
    train_ids = tok(TRAIN, return_tensors='pt', add_special_tokens=False).input_ids
    prefix = tok(PREFIX, return_tensors='pt', add_special_tokens=False).input_ids
    next_ids = tok(NEXT, return_tensors='pt', add_special_tokens=False).input_ids
    heldout = tok(HELDOUT, return_tensors='pt', add_special_tokens=False).input_ids
    warmup_loss = step(native, source_opt, train_ids)
    layer = native.model.language_model.layers[0].linear_attn
    width, heads = layer.head_k_dim, layer.num_k_heads
    if heads != layer.num_v_heads:
        raise ValueError('requires equal key and value heads')
    reverse = torch.arange(width-1, -1, -1)
    perm = (torch.arange(heads)[:, None] * width + reverse).flatten()
    indices = torch.cat((perm, layer.key_dim + perm,
                         torch.arange(2*layer.key_dim, 2*layer.key_dim + layer.value_dim)))
    with torch.no_grad():
        original_cache = native(input_ids=prefix, use_cache=True).past_key_values
    models = {'native': native, 'migrated': deepcopy(native), 'stale_optimizer': deepcopy(native)}
    optimizers = {'native': source_opt}
    for name in ('migrated', 'stale_optimizer'):
        enable(models[name])
        with torch.no_grad():
            for parameter in parameters(models[name]):
                parameter.copy_(parameter[indices])
        optimizer = torch.optim.Adam(parameters(models[name]), lr=LR, foreach=False)
        for source, target in zip(parameters(native), parameters(models[name]), strict=True):
            state = deepcopy(source_opt.state[source])
            if name == 'migrated':
                state['exp_avg'] = state['exp_avg'][indices].clone()
                state['exp_avg_sq'] = state['exp_avg_sq'][indices].clone()
            optimizer.state[target] = state
        optimizers[name] = optimizer

    migrated_cache = deepcopy(original_cache)
    migrated_cache.layers[0].recurrent_states = migrated_cache.layers[0].recurrent_states[:, :, reverse, :].clone()
    migrated_cache.layers[0].conv_states = migrated_cache.layers[0].conv_states[:, indices, :].clone()

    @torch.no_grad()
    def decode(model, cache):
        return model(input_ids=next_ids, past_key_values=deepcopy(cache), use_cache=True).logits.float()

    @torch.no_grad()
    def fresh(model):
        return model(input_ids=prefix, use_cache=True).past_key_values

    @torch.no_grad()
    def held(model):
        return model(input_ids=heldout, use_cache=False, logits_to_keep=1).logits.float()

    def gap(a, b):
        return float((a-b).abs().max())

    native_initial = decode(native, original_cache)
    before = {'migrated_cache_gap': gap(native_initial, decode(models['migrated'], migrated_cache)),
              'stale_cache_gap': gap(native_initial, decode(models['migrated'], original_cache)),
              'rebuilt_cache_gap': gap(native_initial, decode(models['migrated'], fresh(models['migrated'])))}
    traces = []
    for n in range(1, AFTER+1):
        losses = {name: step(model, optimizers[name], train_ids) for name, model in models.items()}
        logits = {name: held(model) for name, model in models.items()}
        caches = {name: fresh(model) for name, model in models.items()}
        baseline = decode(native, caches['native'])
        traces.append({'step': n, 'train_loss': losses,
                       'heldout_gap': {name: gap(logits['native'], logits[name]) for name in ('migrated', 'stale_optimizer')},
                       'rebuilt_cache_decode_gap': {name: gap(baseline, decode(models[name], caches[name]))
                                                    for name in ('migrated', 'stale_optimizer')},
                       'old_cache_vs_rebuilt_same_model': {
                           'native': gap(decode(native, original_cache), baseline),
                           'migrated': gap(decode(models['migrated'], migrated_cache), decode(models['migrated'], caches['migrated']))}})
        print(f'Joint state migration step {n}/{AFTER}: {traces[-1]}', flush=True)
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'layer': 0, 'head_width': width, 'key_heads': heads,
            'warmup_steps': 1, 'warmup_loss': warmup_loss, 'learning_rate': LR,
            'train': TRAIN, 'prefix': PREFIX, 'forced_continuation': NEXT, 'heldout': HELDOUT,
            'before_training': before, 'after_training': traces,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'helper_sha256': sha256(Path(__file__).with_name('bench_qwen35_recurrent_permutation_adam.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
