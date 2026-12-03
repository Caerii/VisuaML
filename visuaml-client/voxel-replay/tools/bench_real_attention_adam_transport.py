"""Test Adam update and state transport for a pretrained attention rewrite."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_real_attention_gauge import HELDOUT, STEPS, TRAIN, trainable
from bench_real_attention_anisotropic import gradients, transform

LR, BETA1, BETA2, EPS = .0001, .9, .999, 1e-8


class AdamInOriginalCoordinates:
    """Keep moments in original coordinates when parameter = scale * original."""
    def __init__(self):
        self.moments = None
        self.step_number = 0

    @torch.no_grad()
    def step(self, parameters, gradients_, scales):
        if self.moments is None:
            self.moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in parameters]
        self.step_number += 1
        for p, gradient, scale, (m, v) in zip(parameters, gradients_, scales, self.moments):
            original_gradient = gradient * scale
            m.mul_(BETA1).add_(original_gradient, alpha=1-BETA1)
            v.mul_(BETA2).addcmul_(original_gradient, original_gradient, value=1-BETA2)
            mhat = m / (1-BETA1**self.step_number)
            vhat = v / (1-BETA2**self.step_number)
            p.add_(-LR * scale * mhat / (vhat.sqrt() + EPS))


def parameter_views(attention):
    width = attention.c_proj.weight.shape[0]
    return (attention.c_attn.weight[:, 2*width:], attention.c_attn.bias[2*width:], attention.c_proj.weight)


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    source = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    arms = {'native': source, 'ordinary': deepcopy(source), 'transported': deepcopy(source)}
    scales = torch.linspace(.5, 2., source.transformer.h[0].attn.c_proj.weight.shape[0])
    transform(arms['ordinary'], scales)
    transform(arms['transported'], scales)
    attention = {name: trainable(model) for name, model in arms.items()}
    optimizers = {name: AdamInOriginalCoordinates() for name in arms}
    training = [tok(text, return_tensors='pt', add_special_tokens=False).input_ids for text in TRAIN]
    heldout = [tok(text, return_tensors='pt', add_special_tokens=False).input_ids for text in HELDOUT]
    traces = []
    for step in range(STEPS + 1):
        outputs, losses = {}, {}
        for name, model in arms.items():
            with torch.no_grad():
                outputs[name] = [model(input_ids=ids, use_cache=False).logits[:, -1].float() for ids in heldout]
            if step < STEPS:
                losses[name] = sum(model(input_ids=ids, labels=ids, use_cache=False).loss for ids in training) / len(training)
        gaps = {name: max(float((a-b).abs().max()) for a, b in zip(outputs['native'], outputs[name]))
                for name in ('ordinary', 'transported')}
        traces.append({'step': step, 'max_heldout_logit_gaps': gaps,
                       'train_loss': {name: float(loss.detach()) for name, loss in losses.items()}})
        if step < STEPS:
            for name in arms:
                losses[name].backward()
                mapping = (scales, scales, scales.reciprocal()[:, None]) if name == 'transported' else (1., 1., 1.)
                optimizers[name].step(parameter_views(attention[name]), gradients(attention[name]), mapping)
                attn = attention[name]
                attn.c_attn.weight.grad = attn.c_attn.bias.grad = attn.c_proj.weight.grad = None
    if max(traces[0]['max_heldout_logit_gaps'].values()) > 1e-4:
        raise AssertionError('Initial rewrite did not preserve outputs')
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'torch': torch.__version__, 'layer': 0,
            'scale_min': .5, 'scale_max': 2., 'scale_rule': 'linear by value channel', 'steps': STEPS,
            'adam': {'learning_rate': LR, 'beta1': BETA1, 'beta2': BETA2, 'epsilon': EPS,
                     'weight_decay': 0, 'initial_state': 'zero'},
            'train': TRAIN, 'heldout': HELDOUT, 'traces': traces,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
