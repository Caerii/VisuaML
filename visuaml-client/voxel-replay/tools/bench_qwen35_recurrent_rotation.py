"""Probe rotation equivariance after Qwen3.5's recurrent convolution/activation."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

CASES = (('The botanist opened the greenhouse at sunrise.', ' She noticed'),
         ('A mechanic checked the aircraft before takeoff.', ' The engine'))


def rotate_last(x):
    """Rotate the first two coordinates of each key/query vector by 45 degrees."""
    a, b = x[..., 0], x[..., 1]
    return torch.cat((((a-b)/math.sqrt(2)).unsqueeze(-1),
                      ((a+b)/math.sqrt(2)).unsqueeze(-1), x[..., 2:]), dim=-1)


def rotate_state(state):
    a, b = state[:, :, 0, :], state[:, :, 1, :]
    return torch.cat((((a-b)/math.sqrt(2)).unsqueeze(2),
                      ((a+b)/math.sqrt(2)).unsqueeze(2), state[:, :, 2:, :]), dim=2)


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    layer = model.model.language_model.layers[0].linear_attn
    original_chunk, original_recurrent = layer.chunk_gated_delta_rule, layer.recurrent_gated_delta_rule

    def wrap(function, mode):
        def invoke(query, key, value, **kwargs):
            if mode != 'native':
                query = rotate_last(query)
            if mode == 'paired':
                key = rotate_last(key)
            return function(query, key, value, **kwargs)
        return invoke

    def execute(prefix, suffix, mode):
        layer.chunk_gated_delta_rule = wrap(original_chunk, mode)
        layer.recurrent_gated_delta_rule = wrap(original_recurrent, mode)
        prefix_ids = tok(prefix, return_tensors='pt', add_special_tokens=False).input_ids
        suffix_ids = tok(suffix, add_special_tokens=False).input_ids
        out = model(input_ids=prefix_ids, use_cache=True)
        cache = out.past_key_values
        rows = []
        def save(output):
            return {'logits': output.logits[0, -1].float().clone(),
                    'state': cache.layers[0].recurrent_states.float().clone(),
                    'conv': cache.layers[0].conv_states.float().clone()}
        rows.append(save(out))
        for token in suffix_ids:
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            rows.append(save(out))
        return rows

    def gap(a, b):
        return float((a-b).abs().max())

    results = []
    try:
        for prefix, suffix in CASES:
            native, paired, query_only = (execute(prefix, suffix, mode) for mode in ('native', 'paired', 'query_only'))
            row = {'prefix': prefix, 'suffix': suffix, 'observations': len(native),
                   'paired_logit_gap': max(gap(a['logits'], b['logits']) for a, b in zip(native, paired, strict=True)),
                   'paired_state_rotation_gap': max(gap(rotate_state(a['state']), b['state']) for a, b in zip(native, paired, strict=True)),
                   'paired_conv_gap': max(gap(a['conv'], b['conv']) for a, b in zip(native, paired, strict=True)),
                   'query_only_logit_gap': max(gap(a['logits'], b['logits']) for a, b in zip(native, query_only, strict=True))}
            results.append(row)
            print(f'Rotation probe: {row}', flush=True)
    finally:
        layer.chunk_gated_delta_rule, layer.recurrent_gated_delta_rule = original_chunk, original_recurrent

    # A small explicit witness, independent of the transformer: nonlinear SiLU
    # cannot in general be moved through this rotation.
    x = torch.tensor([[1., -1.]], dtype=torch.float64)
    nonlinear = {'input': x.tolist(), 'silu_after_rotation': F.silu(rotate_last(x)).tolist(),
                 'rotation_after_silu': rotate_last(F.silu(x)).tolist(),
                 'max_gap': gap(F.silu(rotate_last(x)), rotate_last(F.silu(x)))}
    return {'checkpoint': str(checkpoint), 'layer': 0, 'dtype': 'float32', 'device': 'cpu',
            'torch': torch.__version__, 'transformers': transformers.__version__,
            'rotation': '45 degrees on the first two key coordinates of every head after convolution and SiLU',
            'cases': results, 'silu_witness_float64': nonlinear,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
