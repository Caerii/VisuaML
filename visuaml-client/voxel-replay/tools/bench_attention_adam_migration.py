"""Rewrite pretrained attention after Adam has accumulated optimizer state."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_real_attention_gauge import HELDOUT, TRAIN, trainable
from bench_real_attention_anisotropic import gradients, transform
from bench_real_attention_adam_transport import AdamInOriginalCoordinates, parameter_views

WARMUP, AFTER = 2, 4


def train_step(model, attn, optimizer, inputs, mapping):
    loss = sum(model(input_ids=ids, labels=ids, use_cache=False).loss for ids in inputs) / len(inputs)
    loss.backward()
    optimizer.step(parameter_views(attn), gradients(attn), mapping)
    attn.c_attn.weight.grad = attn.c_attn.bias.grad = attn.c_proj.weight.grad = None
    return float(loss.detach())


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    native = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    attention = trainable(native)
    optimizer = AdamInOriginalCoordinates()
    training = [tok(text, return_tensors='pt', add_special_tokens=False).input_ids for text in TRAIN]
    heldout = [tok(text, return_tensors='pt', add_special_tokens=False).input_ids for text in HELDOUT]
    warmup_loss = [train_step(native, attention, optimizer, training, (1., 1., 1.)) for _ in range(WARMUP)]
    scales = torch.linspace(.5, 2., attention.c_proj.weight.shape[0])
    mappings = (scales, scales, scales.reciprocal()[:, None])
    arms = {'native': native, **{name: deepcopy(native) for name in ('transported', 'state_only', 'naive_copy', 'reset')}}
    for name in ('transported', 'state_only', 'naive_copy', 'reset'):
        transform(arms[name], scales)
    attentions = {name: trainable(model) for name, model in arms.items()}
    optimizers = {name: deepcopy(optimizer) for name in arms}
    optimizers['reset'] = AdamInOriginalCoordinates()
    # State-only maps the stored gradients into rewritten coordinates but then
    # takes ordinary Adam steps there; it does not transport the parameter update.
    for (first, second), scale in zip(optimizers['state_only'].moments, mappings):
        first.div_(scale)
        second.div_(scale * scale)
    traces = []
    for step in range(AFTER + 1):
        outputs = {}
        for name, model in arms.items():
            with torch.no_grad():
                outputs[name] = [model(input_ids=ids, use_cache=False).logits[:, -1].float() for ids in heldout]
        gaps = {name: max(float((x-y).abs().max()) for x, y in zip(outputs['native'], outputs[name]))
                for name in arms if name != 'native'}
        losses = {}
        if step < AFTER:
            for name, model in arms.items():
                mapping = mappings if name == 'transported' else (1., 1., 1.)
                losses[name] = train_step(model, attentions[name], optimizers[name], training, mapping)
        traces.append({'steps_after_rewrite': step, 'max_heldout_logit_gaps': gaps, 'train_loss': losses})
    if max(traces[0]['max_heldout_logit_gaps'].values()) > 1e-4:
        raise AssertionError('Rewrite failed to preserve initial outputs')
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'torch': torch.__version__,
            'layer': 0, 'scale_min': .5, 'scale_max': 2., 'warmup_steps': WARMUP,
            'steps_after_rewrite': AFTER, 'warmup_loss': warmup_loss, 'train': TRAIN, 'heldout': HELDOUT,
            'traces': traces, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
