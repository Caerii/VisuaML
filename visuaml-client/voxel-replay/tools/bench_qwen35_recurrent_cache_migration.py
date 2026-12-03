"""Move a populated recurrent cache when query/key coordinates are permuted."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_recurrent_permutation import CASES


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32,
                                                              local_files_only=True).eval()
    layer = model.model.language_model.layers[0].linear_attn
    width, heads = layer.head_k_dim, layer.num_k_heads
    if heads != layer.num_v_heads:
        raise ValueError('This check assumes equal key and value head counts')
    key_dim, value_dim = layer.key_dim, layer.value_dim
    permutation = torch.arange(width - 1, -1, -1)
    head_perm = (torch.arange(heads)[:, None] * width + permutation).flatten()
    indices = torch.cat((head_perm, key_dim + head_perm,
                         torch.arange(2 * key_dim, 2 * key_dim + value_dim)))
    original_qkv, original_conv = layer.in_proj_qkv.weight.clone(), layer.conv1d.weight.clone()
    def configure(rewritten):
        layer.in_proj_qkv.weight.copy_(original_qkv[indices] if rewritten else original_qkv)
        layer.conv1d.weight.copy_(original_conv[indices] if rewritten else original_conv)
    def migrate(cache, state, conv):
        result = deepcopy(cache)
        if state:
            result.layers[0].recurrent_states = result.layers[0].recurrent_states[:, :, permutation, :].clone()
        if conv:
            result.layers[0].conv_states = result.layers[0].conv_states[:, indices, :].clone()
        return result
    def decode(cache, suffix):
        observations = []
        for token in tok(suffix, add_special_tokens=False).input_ids:
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            observations.append({'logits': out.logits[0, -1].float().clone(),
                                 'state': cache.layers[0].recurrent_states.float().clone(),
                                 'conv': cache.layers[0].conv_states.float().clone()})
        return observations
    def gap(a, b):
        return float((a-b).abs().max())
    rows = []
    for prefix, suffix in CASES:
        configure(False)
        prefix_ids = tok(prefix, add_special_tokens=False).input_ids
        populated = model(input_ids=torch.tensor([prefix_ids]), use_cache=True).past_key_values
        baseline = decode(deepcopy(populated), suffix)
        migrated = migrate(populated, True, True)
        state_only = migrate(populated, True, False)
        conv_only = migrate(populated, False, True)
        stale = deepcopy(populated)
        configure(True)
        rebuilt = model(input_ids=torch.tensor([prefix_ids]), use_cache=True).past_key_values
        initial_state_gap = gap(migrated.layers[0].recurrent_states, rebuilt.layers[0].recurrent_states)
        initial_conv_gap = gap(migrated.layers[0].conv_states, rebuilt.layers[0].conv_states)
        arms = {'migrated': decode(migrated, suffix), 'rebuilt': decode(rebuilt, suffix),
                'state_only': decode(state_only, suffix), 'conv_only': decode(conv_only, suffix),
                'stale': decode(stale, suffix)}
        metrics = {}
        for name, values in arms.items():
            metrics[name] = {'logit_max_abs': max(gap(a['logits'], b['logits']) for a,b in zip(baseline, values)),
                             'state_vs_permuted_max_abs': max(gap(a['state'][:, :, permutation, :], b['state']) for a,b in zip(baseline, values)),
                             'conv_vs_permuted_max_abs': max(gap(a['conv'][:, indices, :], b['conv']) for a,b in zip(baseline, values))}
        rows.append({'prefix': prefix, 'suffix': suffix, 'decode_steps': len(baseline),
                     'initial_cache_vs_rebuild': {'state_max_abs': initial_state_gap, 'conv_max_abs': initial_conv_gap},
                     'arms': metrics})
        print(f'Completed populated-cache migration: {prefix}', flush=True)
    configure(False)
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'layer': 0, 'key_heads': heads, 'head_width': width,
            'permutation': 'reverse key coordinates within each head', 'rows': rows,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
