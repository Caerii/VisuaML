"""Replay fixed-stream memory perturbations with captured Qwen3.5 gates."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

from visuaml.fast_weights.delta_stability import delta_difference_gain
from bench_qwen35_decayed_write_order import write

TEXTS = ('On a quiet morning the field researcher walked along the river, recording the water level '
         'and noting the birds that gathered beside the reeds near the old wooden bridge.',
         'The engineer inspected a set of instruments before the experiment began, then wrote the '
         'measurements into a notebook and asked a colleague to check the calibration.',
         'A small theater prepared for its opening night as the performers reviewed their lines, '
         'the technicians tested the lights, and the audience waited outside the entrance.')
LAYERS, PREFIX, HORIZON = (0, 8, 16), 4, 16


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    captured, old = {}, {}
    for index in LAYERS:
        layer = model.model.language_model.layers[index].linear_attn
        old[index] = layer.chunk_gated_delta_rule
        def wrapper(q, k, v, _i=index, **kwargs):
            captured[_i] = tuple(t.detach().clone() for t in (q, k, v, kwargs['g'], kwargs['beta']))
            return old[_i](q, k, v, **kwargs)
        layer.chunk_gated_delta_rule = wrapper
    rows = []
    torch.manual_seed(20981)
    try:
        for text_index, text in enumerate(TEXTS):
            captured.clear()
            ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
            if ids.shape[1] < PREFIX+HORIZON:
                raise ValueError('text is too short')
            model(input_ids=ids[:, :PREFIX+HORIZON], use_cache=False, logits_to_keep=1)
            for index in LAYERS:
                q, k, v, g, beta = captured[index]
                kd = k.double()
                keys = kd / (kd.square().sum(dim=-1, keepdim=True)+1e-6).sqrt()
                for head in range(keys.shape[2]):
                    state = torch.zeros(keys.shape[-1], v.shape[-1], dtype=torch.float64)
                    for t in range(PREFIX):
                        state = write(state, keys[0, t, head], v[0, t, head].double(),
                                      beta[0, t, head].double(), g[0, t, head].double().exp())
                    first_key = keys[0, PREFIX, head]
                    seed = torch.randn(first_key.shape, dtype=torch.float64)
                    orth = seed-first_key*(seed@first_key)/(first_key@first_key)
                    value_dir = torch.randn(v.shape[-1], dtype=torch.float64)
                    value_dir /= value_dir.norm()
                    for direction, key_dir in (('aligned', first_key), ('orthogonal', orth)):
                        initial = torch.outer(key_dir/key_dir.norm(), value_dir)*.1
                        diff, bound = initial.clone(), float(initial.norm())
                        norms, bounds = [], []
                        for t in range(PREFIX, PREFIX+HORIZON):
                            key = keys[0, t, head]
                            strength, decay = float(beta[0, t, head]), float(g[0, t, head].double().exp())
                            diff = decay*(diff-strength*torch.outer(key, key @ diff))
                            bound *= delta_difference_gain(key.numpy(), strength, decay)
                            norms.append(float(diff.norm()))
                            bounds.append(bound)
                        sl = slice(PREFIX, PREFIX+HORIZON)
                        args = (q[:, sl, head:head+1], k[:, sl, head:head+1], v[:, sl, head:head+1],
                                g[:, sl, head:head+1], beta[:, sl, head:head+1])
                        _, native_final = torch_recurrent_gated_delta_rule(*args, state.float()[None, None], True, True)
                        _, perturbed_final = torch_recurrent_gated_delta_rule(*args, (state+initial).float()[None, None], True, True)
                        kernel_diff = (perturbed_final-native_final)[0, 0].double()
                        rows.append({'text_index': text_index, 'layer': index, 'head': head, 'direction': direction,
                                     'initial_norm': float(initial.norm()), 'final_norm': norms[-1],
                                     'final_bound': bounds[-1], 'norms': norms, 'bounds': bounds,
                                     'kernel_max_abs_error': float((kernel_diff-diff).abs().max()),
                                     'max_norm_minus_bound': max(n-b for n, b in zip(norms, bounds, strict=True))})
            print(f'Fixed-stream perturbations completed text {text_index+1}/{len(TEXTS)}', flush=True)
    finally:
        for index in LAYERS:
            model.model.language_model.layers[index].linear_attn.chunk_gated_delta_rule = old[index]
    summary = {direction: {'cases': len(selected),
                           'median_final_fraction': statistics.median(r['final_norm']/r['initial_norm'] for r in selected),
                           'median_bound_fraction': statistics.median(r['final_bound']/r['initial_norm'] for r in selected)}
               for direction in ('aligned', 'orthogonal')
               for selected in ([r for r in rows if r['direction']==direction],)}
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model/kernel, float64 analytical replay', 'texts': TEXTS,
            'layers': LAYERS, 'prefix': PREFIX, 'horizon': HORIZON, 'seed': 20981,
            'summary': summary, 'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'library_sha256': sha256(Path(__file__).parents[2].joinpath('backend/visuaml/fast_weights/delta_stability.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
