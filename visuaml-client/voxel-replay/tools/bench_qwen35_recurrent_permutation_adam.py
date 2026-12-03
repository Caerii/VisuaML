"""Train through a recurrent key/query permutation with Adam-state migration."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

TRAIN = 'The archive code is red moon.'
HELDOUT = 'The scientist wrote the result in a notebook.'
WARMUP, AFTER, LR = 1, 2, .0001


def parameters(model):
    layer = model.model.language_model.layers[0].linear_attn
    return (layer.in_proj_qkv.weight, layer.conv1d.weight)


def enable(model):
    for p in model.parameters():
        p.requires_grad_(False)
    for p in parameters(model):
        p.requires_grad_(True)


def step(model, optimizer, ids):
    out = model(input_ids=ids, labels=ids, use_cache=False)
    loss = out.loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(loss.detach())


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    native = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32,
                                                              local_files_only=True).eval()
    enable(native)
    native_opt = torch.optim.Adam(parameters(native), lr=LR, foreach=False)
    train = tok(TRAIN, return_tensors='pt', add_special_tokens=False).input_ids
    heldout = tok(HELDOUT, return_tensors='pt', add_special_tokens=False).input_ids
    warmup = [step(native, native_opt, train) for _ in range(WARMUP)]
    layer = native.model.language_model.layers[0].linear_attn
    width, heads = layer.head_k_dim, layer.num_k_heads
    if heads != layer.num_v_heads:
        raise ValueError('This check assumes equal key and value head counts')
    kd, vd = layer.key_dim, layer.value_dim
    perm = (torch.arange(heads)[:, None] * width + torch.arange(width - 1, -1, -1)).flatten()
    indices = torch.cat((perm, kd + perm, torch.arange(2 * kd, 2 * kd + vd)))
    models = {'native': native, 'migrated': deepcopy(native), 'stale_state': deepcopy(native)}
    optimizers = {'native': native_opt}
    for name in ('migrated', 'stale_state'):
        enable(models[name])
        with torch.no_grad():
            for p in parameters(models[name]):
                p.copy_(p[indices])
        optimizer = torch.optim.Adam(parameters(models[name]), lr=LR, foreach=False)
        for source, target in zip(parameters(native), parameters(models[name])):
            state = deepcopy(native_opt.state[source])
            if name == 'migrated':
                state['exp_avg'] = state['exp_avg'][indices].clone()
                state['exp_avg_sq'] = state['exp_avg_sq'][indices].clone()
            optimizer.state[target] = state
        optimizers[name] = optimizer
    traces = []
    for n in range(AFTER + 1):
        logits = {}
        with torch.no_grad():
            for name, model in models.items():
                logits[name] = model(input_ids=heldout, use_cache=False, logits_to_keep=1).logits.float()
        gaps = {name: float((logits['native'] - logits[name]).abs().max()) for name in ('migrated', 'stale_state')}
        state_gap = max(float((native_opt.state[a]['exp_avg'][indices] - optimizers['migrated'].state[b]['exp_avg']).abs().max())
                        for a,b in zip(parameters(native), parameters(models['migrated'])))
        losses = {}
        if n < AFTER:
            for name, model in models.items():
                losses[name] = step(model, optimizers[name], train)
        traces.append({'steps_after_rewrite': n, 'max_heldout_logit_gaps': gaps,
                       'migrated_first_moment_max_abs_gap': state_gap, 'train_loss': losses})
        print(f'Qwen3.5 recurrent Adam step {n}/{AFTER}', flush=True)
    if max(traces[0]['max_heldout_logit_gaps'].values()) > 1e-4:
        raise AssertionError('Initial rewrite did not preserve outputs')
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'layer': 0, 'key_heads': heads, 'head_width': width,
            'warmup_steps': WARMUP, 'steps_after_rewrite': AFTER, 'learning_rate': LR,
            'train': TRAIN, 'heldout': HELDOUT, 'warmup_loss': warmup, 'traces': traces,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
