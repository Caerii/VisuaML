"""Migrate AdamW state through Qwen3.5 recurrent-memory readout scaling."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen_gqa_adamw_migration import DirectTransport, adamw, train
from bench_qwen35_recurrent_readout_adam import parameters, transform

TRAIN = ('The archive code is red moon.', 'A glass of water was placed on the')
HELDOUT = ('The scientist wrote the result in a notebook.', 'A bicycle leaned against the wall.')
WARMUP, AFTER = 2, 3


def layer(model):
    return model.model.language_model.layers[0].linear_attn


def configure(model):
    for p in model.parameters():
        p.requires_grad_(False)
    result = parameters(layer(model))
    for p in result:
        p.requires_grad_(True)
    return result


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    native = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    original_params = configure(native)
    original_opt = adamw(original_params)
    training = [tok(x, return_tensors='pt', add_special_tokens=False).input_ids for x in TRAIN]
    heldout = [tok(x, return_tensors='pt', add_special_tokens=False).input_ids for x in HELDOUT]
    warmup = [train(native, original_params, original_opt, training) for _ in range(WARMUP)]
    width, heads = layer(native).head_v_dim, layer(native).num_v_heads
    scale = torch.linspace(.5, 2., width)
    factors = (scale, scale.repeat(heads).reciprocal()[None, :])
    models = {'native': native, **{name: deepcopy(native) for name in ('migrated', 'state_only', 'reset')}}
    for name in ('migrated', 'state_only', 'reset'):
        transform(layer(models[name]), scale)
    params = {name: configure(model) for name, model in models.items()}
    optimizers = {'native': original_opt,
                  'migrated': DirectTransport(params['migrated'], original_opt, original_params, factors),
                  'state_only': adamw(params['state_only']), 'reset': adamw(params['reset'])}
    optimizers['state_only'].load_state_dict(deepcopy(original_opt.state_dict()))
    for p, factor in zip(params['state_only'], factors, strict=True):
        optimizers['state_only'].state[p]['exp_avg'].div_(factor)
        optimizers['state_only'].state[p]['exp_avg_sq'].div_(factor.square())
    traces = []
    for step in range(AFTER+1):
        with torch.no_grad():
            outputs = {name: [model(input_ids=x, use_cache=False, logits_to_keep=1).logits.float() for x in heldout]
                       for name, model in models.items()}
            gaps = {name: max(float((a-b).abs().max()) for a, b in zip(outputs['native'], outputs[name], strict=True))
                    for name in models if name != 'native'}
            parameter_gap = max(float((a-b*factor).abs().max()) for a, b, factor in
                                zip(params['migrated'], params['native'], factors, strict=True))
        losses = {name: train(model, params[name], optimizers[name], training) for name, model in models.items()} if step < AFTER else {}
        traces.append({'step': step, 'max_heldout_logit_gap': gaps, 'migrated_parameter_gap': parameter_gap,
                       'train_loss': losses})
        print(f'Qwen3.5 readout AdamW step {step}/{AFTER}: {gaps}', flush=True)
    if max(traces[0]['max_heldout_logit_gap'].values()) > 1e-4:
        raise AssertionError('Initial rewrite did not preserve outputs')
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'layer': 0, 'value_heads': heads, 'head_width': width,
            'warmup_steps': WARMUP, 'after_steps': AFTER, 'optimizer': original_opt.defaults,
            'train': TRAIN, 'heldout': HELDOUT, 'warmup_loss': warmup, 'traces': traces,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'adapter_sha256': sha256(Path(__file__).with_name('bench_qwen_gqa_adamw_migration.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
