"""Rotate a populated Qwen3.5 recurrent state and resume decoding."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_recurrent_rotation import CASES, rotate_last, rotate_state


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    layer = model.model.language_model.layers[0].linear_attn
    original = (layer.chunk_gated_delta_rule, layer.recurrent_gated_delta_rule)

    def wrapped(function):
        def call(q, k, v, **kwargs):
            return function(rotate_last(q), rotate_last(k), v, **kwargs)
        return call

    def configure(rotated):
        layer.chunk_gated_delta_rule = wrapped(original[0]) if rotated else original[0]
        layer.recurrent_gated_delta_rule = wrapped(original[1]) if rotated else original[1]

    def decode(cache, suffix_ids):
        values = []
        for token in suffix_ids:
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            values.append({'logits': out.logits[0, -1].float().clone(),
                           'state': cache.layers[0].recurrent_states.float().clone(),
                           'conv': cache.layers[0].conv_states.float().clone()})
        return values

    def gap(a, b):
        return float((a-b).abs().max())

    rows = []
    try:
        for prefix, suffix in CASES:
            configure(False)
            ids = tok(prefix, return_tensors='pt', add_special_tokens=False).input_ids
            suffix_ids = tok(suffix, add_special_tokens=False).input_ids
            populated = model(input_ids=ids, use_cache=True).past_key_values
            baseline = decode(deepcopy(populated), suffix_ids)
            migrated = deepcopy(populated)
            migrated.layers[0].recurrent_states = rotate_state(migrated.layers[0].recurrent_states)
            configure(True)
            rebuilt = model(input_ids=ids, use_cache=True).past_key_values
            arms = {'migrated': decode(migrated, suffix_ids),
                    'rebuilt': decode(rebuilt, suffix_ids),
                    'stale': decode(deepcopy(populated), suffix_ids)}
            metrics = {name: {'logit_gap': max(gap(a['logits'], b['logits']) for a, b in zip(baseline, values, strict=True)),
                              'state_gap': max(gap(rotate_state(a['state']), b['state']) for a, b in zip(baseline, values, strict=True)),
                              'conv_gap': max(gap(a['conv'], b['conv']) for a, b in zip(baseline, values, strict=True))}
                       for name, values in arms.items()}
            rows.append({'prefix': prefix, 'suffix': suffix, 'decode_tokens': len(suffix_ids), 'arms': metrics})
            print(f'Rotated live cache: {rows[-1]}', flush=True)
    finally:
        configure(False)
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32', 'layer': 0, 'cases': rows,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'helper_sha256': sha256(Path(__file__).with_name('bench_qwen35_recurrent_rotation.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
