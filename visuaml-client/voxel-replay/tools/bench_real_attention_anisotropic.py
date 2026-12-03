"""Compare scalar and per-channel optimizer transport in pretrained attention."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_real_attention_gauge import HELDOUT, LEARNING_RATE, STEPS, TRAIN, trainable


@torch.no_grad()
def transform(model, scales):
    attention = model.transformer.h[0].attn
    width = len(scales)
    attention.c_attn.weight[:, 2 * width:] *= scales
    attention.c_attn.bias[2 * width:] *= scales
    attention.c_proj.weight /= scales[:, None]


def gradients(attention):
    width = attention.c_proj.weight.shape[0]
    return (attention.c_attn.weight.grad[:, 2 * width:], attention.c_attn.bias.grad[2 * width:],
            attention.c_proj.weight.grad)


@torch.no_grad()
def update(attention, arm, scales, scalar):
    width = len(scales)
    v, b, o = gradients(attention)
    vf = scales.square() if arm == 'transported' else (scalar if arm == 'scalar' else 1.)
    of = scales.square().reciprocal()[:, None] if arm == 'transported' else (scalar if arm == 'scalar' else 1.)
    attention.c_attn.weight[:, 2 * width:] -= LEARNING_RATE * vf * v
    attention.c_attn.bias[2 * width:] -= LEARNING_RATE * vf * b
    attention.c_proj.weight -= LEARNING_RATE * of * o
    attention.c_attn.weight.grad = attention.c_attn.bias.grad = attention.c_proj.weight.grad = None


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    source = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    arms = {name: deepcopy(source) for name in ('ordinary', 'scalar', 'transported')}
    arms['native'] = source
    scales = torch.linspace(.5, 2., source.transformer.h[0].attn.c_proj.weight.shape[0])
    for name in ('ordinary', 'scalar', 'transported'):
        transform(arms[name], scales)
    attentions = {name: trainable(model) for name, model in arms.items()}
    training = [tok(text, return_tensors='pt', add_special_tokens=False).input_ids for text in TRAIN]
    heldout = [tok(text, return_tensors='pt', add_special_tokens=False).input_ids for text in HELDOUT]
    traces, scalar = [], None
    for step in range(STEPS + 1):
        outputs, losses = {}, {}
        for name, model in arms.items():
            with torch.no_grad():
                outputs[name] = [model(input_ids=ids, use_cache=False).logits[:, -1].float() for ids in heldout]
            if step < STEPS:
                losses[name] = sum(model(input_ids=ids, labels=ids, use_cache=False).loss for ids in training) / len(training)
        gaps = {name: max(float((a-b).abs().max()) for a, b in zip(outputs['native'], outputs[name]))
                for name in ('ordinary', 'scalar', 'transported')}
        traces.append({'step': step, 'max_heldout_logit_gaps': gaps,
                       'train_loss': {name: float(loss.detach()) for name, loss in losses.items()}})
        if step < STEPS:
            for loss in losses.values():
                loss.backward()
            if scalar is None:
                native = gradients(attentions['native'])
                changed = gradients(attentions['scalar'])
                desired = (native[0] * scales, native[1] * scales, native[2] / scales[:, None])
                numerator = sum((a*b).sum() for a, b in zip(changed, desired))
                denominator = sum((a*a).sum() for a in changed)
                scalar = float(numerator / denominator)
            for name in arms:
                update(attentions[name], name, scales, scalar)
    if max(traces[0]['max_heldout_logit_gaps'].values()) > 1e-4:
        raise AssertionError('Initial change of basis did not preserve outputs')
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'torch': torch.__version__,
            'layer': 0, 'scale_min': .5, 'scale_max': 2., 'scale_rule': 'linear by value channel',
            'steps': STEPS, 'learning_rate': LEARNING_RATE, 'scalar_first_step_parameter_fit': scalar,
            'train': TRAIN, 'heldout': HELDOUT, 'traces': traces,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
