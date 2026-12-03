"""Test Adam transport across the post-recurrent normalization/readout boundary."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_real_attention_adam_transport import AdamInOriginalCoordinates

TRAIN = 'The small bird landed on the'
HELDOUT = 'The scientist wrote the result in a'
STEPS = 2


@torch.no_grad()
def transform(layer, scales):
    layer.norm.weight.mul_(scales)
    repeated = scales.repeat(layer.num_v_heads)
    layer.out_proj.weight.div_(repeated[None, :])


def parameters(layer):
    return (layer.norm.weight, layer.out_proj.weight)


def run(checkpoint):
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    native = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32,
                                                               local_files_only=True).eval()
    arms = {'native': native, 'ordinary': deepcopy(native), 'transported': deepcopy(native)}
    layers = {name: model.model.language_model.layers[0].linear_attn for name, model in arms.items()}
    width = layers['native'].head_v_dim
    heads = layers['native'].num_v_heads
    scales = torch.linspace(.5, 2., width)
    for name in ('ordinary', 'transported'):
        transform(layers[name], scales)
    for name, model in arms.items():
        for p in model.parameters():
            p.requires_grad_(False)
        for p in parameters(layers[name]):
            p.requires_grad_(True)
    optimizers = {name: AdamInOriginalCoordinates() for name in arms}
    training = tokenizer(TRAIN, return_tensors='pt', add_special_tokens=False).input_ids
    heldout = tokenizer(HELDOUT, return_tensors='pt', add_special_tokens=False).input_ids
    traces = []
    for step in range(STEPS + 1):
        outputs, losses = {}, {}
        for name, model in arms.items():
            with torch.no_grad():
                outputs[name] = model(input_ids=heldout, use_cache=False).logits[:, -1].float()
            if step < STEPS:
                losses[name] = model(input_ids=training, labels=training, use_cache=False).loss
        gaps = {name: float((outputs['native']-outputs[name]).abs().max()) for name in ('ordinary', 'transported')}
        traces.append({'step': step, 'max_heldout_logit_gaps': gaps,
                       'train_loss': {name: float(loss.detach()) for name, loss in losses.items()}})
        if step < STEPS:
            for name in arms:
                losses[name].backward()
                params = parameters(layers[name])
                mapping = (scales, scales.repeat(heads).reciprocal()[None, :]) if name == 'transported' else (1., 1.)
                optimizers[name].step(params, [p.grad for p in params], mapping)
                for p in params:
                    p.grad = None
        print(f'Qwen3.5 recurrent readout step {step}/{STEPS}', flush=True)
    if max(traces[0]['max_heldout_logit_gaps'].values()) > 1e-4:
        raise AssertionError('Initial readout rewrite did not preserve outputs')
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'layer': 0, 'value_heads': heads,
            'value_head_width': width, 'scale_min': .5, 'scale_max': 2., 'steps': STEPS,
            'train': TRAIN, 'heldout': HELDOUT, 'traces': traces,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
