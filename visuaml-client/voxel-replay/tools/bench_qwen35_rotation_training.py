"""Train through an internal recurrent rotation using unmodified AdamW state."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_recurrent_rotation import rotate_last
from bench_qwen35_recurrent_permutation_adam import enable, parameters

TRAIN = ('The archive code is red moon.', 'A glass of water was placed on the table.',
         'The storm passed before the boats returned.')
HELDOUT = ('The scientist wrote the result in a notebook.',
           'A mechanic inspected the aircraft before takeoff.')
LR, DECAY = .0001, .1


def attach(model, paired):
    layer = model.model.language_model.layers[0].linear_attn
    for attr in ('chunk_gated_delta_rule', 'recurrent_gated_delta_rule'):
        original = getattr(layer, attr)
        def wrapped(q, k, v, _original=original, **kwargs):
            return _original(rotate_last(q), rotate_last(k) if paired else k, v, **kwargs)
        setattr(layer, attr, wrapped)


def optimizer(model):
    return torch.optim.AdamW(parameters(model), lr=LR, weight_decay=DECAY, foreach=False)


def backward(model, opt, ids):
    opt.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    loss.backward()
    return float(loss.detach())


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    native = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    enable(native)
    base_opt = optimizer(native)
    batches = [tok(s, return_tensors='pt', add_special_tokens=False).input_ids for s in TRAIN]
    heldout = [tok(s, return_tensors='pt', add_special_tokens=False).input_ids for s in HELDOUT]
    warmup_loss = backward(native, base_opt, batches[0])
    base_opt.step()
    models = {'native': native, 'paired': deepcopy(native), 'query_only': deepcopy(native)}
    opts = {'native': base_opt}
    for name in ('paired', 'query_only'):
        enable(models[name])
        attach(models[name], paired=name == 'paired')
        opts[name] = optimizer(models[name])
        opts[name].load_state_dict(deepcopy(base_opt.state_dict()))

    def gap(a, b):
        return float((a-b).abs().max())

    traces = []
    for i in range(len(batches)):
        with torch.no_grad():
            logits = {name: [model(input_ids=ids, use_cache=False, logits_to_keep=1).logits.float()
                             for ids in heldout] for name, model in models.items()}
            out_gaps = {name: max(gap(a, b) for a, b in zip(logits['native'], logits[name], strict=True))
                        for name in ('paired', 'query_only')}
            param_gaps = {name: max(gap(a, b) for a, b in zip(parameters(native), parameters(models[name]), strict=True))
                          for name in ('paired', 'query_only')}
        losses = {name: backward(model, opts[name], batches[i]) for name, model in models.items()}
        gradient_gaps = {name: max(gap(a.grad, b.grad) for a, b in zip(parameters(native), parameters(models[name]), strict=True))
                         for name in ('paired', 'query_only')}
        moment_gaps = {name: max(gap(base_opt.state[a]['exp_avg'], opts[name].state[b]['exp_avg'])
                                 for a, b in zip(parameters(native), parameters(models[name]), strict=True))
                       for name in ('paired', 'query_only')}
        traces.append({'step': i, 'heldout_logit_gap': out_gaps, 'parameter_gap': param_gaps,
                       'gradient_gap': gradient_gaps, 'first_moment_gap': moment_gaps, 'loss': losses})
        for opt in opts.values():
            opt.step()
        print(f'Recurrent rotation training step {i+1}/{len(batches)}: {traces[-1]}', flush=True)
    with torch.no_grad():
        final = {name: [model(input_ids=ids, use_cache=False, logits_to_keep=1).logits.float()
                        for ids in heldout] for name, model in models.items()}
    final_gaps = {name: max(gap(a, b) for a, b in zip(final['native'], final[name], strict=True))
                  for name in ('paired', 'query_only')}
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'layer': 0, 'optimizer': 'AdamW', 'learning_rate': LR,
            'weight_decay': DECAY, 'warmup_steps': 1, 'warmup_loss': warmup_loss, 'train': TRAIN,
            'heldout': HELDOUT, 'post_rewrite_steps': len(batches), 'traces': traces,
            'final_heldout_logit_gap': final_gaps,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'rotation_helper_sha256': sha256(Path(__file__).with_name('bench_qwen35_recurrent_rotation.py').read_bytes()).hexdigest(),
            'parameter_helper_sha256': sha256(Path(__file__).with_name('bench_qwen35_recurrent_permutation_adam.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
