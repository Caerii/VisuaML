"""Mid-training AdamW state migration in a pretrained Qwen GQA layer."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_qwen_gqa_adam_transport import parameters, transform
from bench_real_attention_gauge import TRAIN, HELDOUT

LR, B1, B2, EPS, DECAY = .0001, .9, .999, 1e-5, .1
WARMUP, AFTER = 2, 3


def configure(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    attention = model.model.layers[0].self_attn
    result = parameters(attention)
    for p in result:
        p.requires_grad_(True)
    return result


def adamw(params):
    return torch.optim.AdamW(params, lr=LR, betas=(B1, B2), eps=EPS,
                             weight_decay=DECAY, foreach=False)


class DirectTransport:
    """Diagonal AdamW migration, with state in executable coordinates."""
    def __init__(self, params, native_optimizer, native_params, scales):
        self.params, self.scales = params, scales
        self.state = []
        for original, factor in zip(native_params, scales, strict=True):
            state = native_optimizer.state[original]
            self.state.append([int(state['step'].item()),
                               state['exp_avg'].clone() / factor,
                               state['exp_avg_sq'].clone() / factor.square()])

    @torch.no_grad()
    def step(self):
        for p, factor, state in zip(self.params, self.scales, self.state, strict=True):
            state[0] += 1
            step, m, v = state
            m.lerp_(p.grad, 1-B1)
            v.mul_(B2).addcmul_(p.grad, p.grad, value=1-B2)
            p.mul_(1-LR*DECAY)
            denom = v.sqrt()/(1-B2**step)**.5 + EPS/factor.abs()
            p.add_(-LR/(1-B1**step)*factor.abs()*m/denom)


def train(model, params, optimizer, samples):
    for p in params:
        p.grad = None
    loss = sum(model(input_ids=x, labels=x, use_cache=False).loss for x in samples) / len(samples)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def run(checkpoint):
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    native = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32, local_files_only=True).eval()
    cfg = native.config
    heads, kv = cfg.num_attention_heads, cfg.num_key_value_heads
    assert heads % kv == 0
    head_width = cfg.hidden_size // heads
    value_scale = torch.linspace(.5, 2., kv*head_width)
    output_scale = value_scale.view(kv, head_width).repeat_interleave(heads//kv, dim=0).reshape(-1)
    native_params = configure(native)
    baseline = adamw(native_params)
    training = [tokenizer(text, return_tensors='pt', add_special_tokens=False).input_ids for text in TRAIN]
    heldout = [tokenizer(text, return_tensors='pt', add_special_tokens=False).input_ids for text in HELDOUT]
    warmup_loss = [train(native, native_params, baseline, training) for _ in range(WARMUP)]
    arms = {'native': native, 'migrated': deepcopy(native), 'state_only': deepcopy(native), 'reset': deepcopy(native)}
    for name in ('migrated', 'state_only', 'reset'):
        transform(arms[name].model.layers[0].self_attn, value_scale, output_scale)
    params = {name: configure(model) for name, model in arms.items()}
    scales = [value_scale[:, None]]
    if arms['native'].model.layers[0].self_attn.v_proj.bias is not None:
        scales.append(value_scale)
    scales.append(output_scale.reciprocal()[None, :])
    optimizers = {'native': baseline,
                  'migrated': DirectTransport(params['migrated'], baseline, native_params, scales),
                  'state_only': adamw(params['state_only']), 'reset': adamw(params['reset'])}
    # Map moments correctly, but take uncorrected stock AdamW steps.
    optimizers['state_only'].load_state_dict(deepcopy(baseline.state_dict()))
    for p, factor in zip(params['state_only'], scales, strict=True):
        optimizers['state_only'].state[p]['exp_avg'].div_(factor)
        optimizers['state_only'].state[p]['exp_avg_sq'].div_(factor.square())

    traces = []
    for step in range(AFTER+1):
        with torch.no_grad():
            outputs = {name: [model(input_ids=x, use_cache=False).logits[:, -1].float() for x in heldout]
                       for name, model in arms.items()}
        gaps = {name: max(float((a-b).abs().max()) for a, b in zip(outputs['native'], outputs[name], strict=True))
                for name in arms if name != 'native'}
        param_gap = max(float((a-b*factor).abs().max()) for a, b, factor in
                        zip(params['migrated'], params['native'], scales, strict=True))
        losses = {name: train(model, params[name], optimizers[name], training) for name, model in arms.items()} if step < AFTER else {}
        traces.append({'step': step, 'max_heldout_logit_gap': gaps,
                       'migrated_parameter_gap': param_gap, 'training_loss': losses})
        print(f'Qwen AdamW migration step {step}/{AFTER}: {gaps}', flush=True)
    if max(traces[0]['max_heldout_logit_gap'].values()) > 1e-4:
        raise AssertionError('Initial rewrite did not preserve outputs')
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'dtype': 'float32', 'device': 'cpu', 'heads': heads, 'kv_heads': kv,
            'layer': 0, 'warmup_steps': WARMUP, 'post_rewrite_steps': AFTER,
            'adamw': {'lr': LR, 'betas': [B1, B2], 'eps': EPS, 'weight_decay': DECAY},
            'train': TRAIN, 'heldout': HELDOUT, 'warmup_loss': warmup_loss, 'traces': traces,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
