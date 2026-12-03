"""Test optimizer transport for a value/output reparameterization in DistilGPT-2."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TRAIN = ('The small bird landed on the', 'A glass of water was placed on the')
HELDOUT = ('The scientist wrote the result in a', 'A bicycle was leaning against the')
SCALE = 2.
STEPS = 4
LEARNING_RATE = .002


@torch.no_grad()
def transform(model):
    attention = model.transformer.h[0].attn
    width = attention.c_proj.weight.shape[0]
    attention.c_attn.weight[:, 2 * width:] *= SCALE
    attention.c_attn.bias[2 * width:] *= SCALE
    attention.c_proj.weight /= SCALE


def trainable(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    attention = model.transformer.h[0].attn
    attention.c_attn.weight.requires_grad_(True)
    attention.c_attn.bias.requires_grad_(True)
    attention.c_proj.weight.requires_grad_(True)
    return attention


def update(attention, arm):
    width = attention.c_proj.weight.shape[0]
    with torch.no_grad():
        value_factor = SCALE**2 if arm == 'transported' else 1.
        output_factor = SCALE**-2 if arm == 'transported' else 1.
        attention.c_attn.weight[:, 2 * width:] -= LEARNING_RATE * value_factor * attention.c_attn.weight.grad[:, 2 * width:]
        attention.c_attn.bias[2 * width:] -= LEARNING_RATE * value_factor * attention.c_attn.bias.grad[2 * width:]
        attention.c_proj.weight -= LEARNING_RATE * output_factor * attention.c_proj.weight.grad
    attention.c_attn.weight.grad = None
    attention.c_attn.bias.grad = None
    attention.c_proj.weight.grad = None


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    source = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    arms = {'native': source, 'ordinary': deepcopy(source), 'transported': deepcopy(source)}
    transform(arms['ordinary'])
    transform(arms['transported'])
    attentions = {name: trainable(model) for name, model in arms.items()}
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
                update(attentions[name], name)
    if max(traces[0]['max_heldout_logit_gaps'].values()) > 1e-4:
        raise AssertionError('Initial change of basis did not preserve outputs')
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'torch': torch.__version__,
            'layer': 0, 'scale': SCALE, 'steps': STEPS, 'learning_rate': LEARNING_RATE,
            'train': TRAIN, 'heldout': HELDOUT, 'traces': traces,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
