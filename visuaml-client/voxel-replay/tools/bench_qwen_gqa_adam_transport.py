"""Test Adam coordinate transport in pretrained grouped-query attention."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_real_attention_adam_transport import AdamInOriginalCoordinates
from bench_real_attention_gauge import HELDOUT, TRAIN

STEPS = 2


@torch.no_grad()
def transform(attention, kv_scale, query_scale):
    attention.v_proj.weight.mul_(kv_scale[:, None])
    if attention.v_proj.bias is not None:
        attention.v_proj.bias.mul_(kv_scale)
    attention.o_proj.weight.div_(query_scale[None, :])


def parameters(attention):
    result = [attention.v_proj.weight]
    if attention.v_proj.bias is not None:
        result.append(attention.v_proj.bias)
    result.append(attention.o_proj.weight)
    return result


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    native = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32, local_files_only=True).eval()
    config = native.config
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
    if heads % kv_heads:
        raise ValueError('Query head count must be divisible by key/value head count')
    head_width = config.hidden_size // heads
    kv_scale = torch.linspace(.5, 2., kv_heads * head_width)
    query_scale = kv_scale.view(kv_heads, head_width).repeat_interleave(heads // kv_heads, dim=0).reshape(-1)
    arms = {'native': native, 'ordinary': deepcopy(native), 'transported': deepcopy(native)}
    for name in ('ordinary', 'transported'):
        transform(arms[name].model.layers[0].self_attn, kv_scale, query_scale)
    attentions = {}
    for name, model in arms.items():
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        attentions[name] = model.model.layers[0].self_attn
        for parameter in parameters(attentions[name]):
            parameter.requires_grad_(True)
    optimizers = {name: AdamInOriginalCoordinates() for name in arms}
    training = [tok(text, return_tensors='pt', add_special_tokens=False).input_ids for text in TRAIN]
    heldout = [tok(text, return_tensors='pt', add_special_tokens=False).input_ids for text in HELDOUT]
    traces = []
    for step in range(STEPS + 1):
        outputs, losses = {}, {}
        for name, model in arms.items():
            with torch.no_grad():
                outputs[name] = [model(input_ids=x, use_cache=False).logits[:, -1].float() for x in heldout]
            if step < STEPS:
                losses[name] = sum(model(input_ids=x, labels=x, use_cache=False).loss for x in training) / len(training)
        gaps = {name: max(float((a-b).abs().max()) for a, b in zip(outputs['native'], outputs[name]))
                for name in ('ordinary', 'transported')}
        traces.append({'step': step, 'max_heldout_logit_gaps': gaps,
                       'train_loss': {name: float(loss.detach()) for name, loss in losses.items()}})
        if step < STEPS:
            for name in arms:
                losses[name].backward()
                params = parameters(attentions[name])
                factors = [kv_scale[:, None]]
                if attentions[name].v_proj.bias is not None:
                    factors.append(kv_scale)
                factors.append(query_scale.reciprocal()[None, :])
                if name != 'transported':
                    factors = [1.] * len(params)
                optimizers[name].step(params, [p.grad for p in params], factors)
                for p in params:
                    p.grad = None
        print(f'Qwen grouped attention step {step}/{STEPS}', flush=True)
    if max(traces[0]['max_heldout_logit_gaps'].values()) > 1e-4:
        raise AssertionError('Initial grouped-query rewrite did not preserve outputs')
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'layer': 0, 'query_heads': heads, 'kv_heads': kv_heads, 'head_width': head_width,
            'value_bias': attentions['native'].v_proj.bias is not None,
            'scale_min': .5, 'scale_max': 2., 'steps': STEPS, 'train': TRAIN, 'heldout': HELDOUT,
            'traces': traces, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
