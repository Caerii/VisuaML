"""Check key/query coordinate permutation in real recurrent state and reads."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

CASES = (('The weather today is', ' pleasantly warm.'),
         ('The archive code is red moon.', ' The code was'))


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
    original_qkv = layer.in_proj_qkv.weight.clone()
    original_conv = layer.conv1d.weight.clone()
    def set_permutation(query_only):
        indices = torch.cat((head_perm,
                             key_dim + (torch.arange(key_dim) if query_only else head_perm),
                             torch.arange(2 * key_dim, 2 * key_dim + value_dim)))
        layer.in_proj_qkv.weight.copy_(original_qkv[indices])
        layer.conv1d.weight.copy_(original_conv[indices])
        return indices
    def restore():
        layer.in_proj_qkv.weight.copy_(original_qkv)
        layer.conv1d.weight.copy_(original_conv)
    def execute(prefix, suffix):
        prefix_ids = tok(prefix, add_special_tokens=False).input_ids
        suffix_ids = tok(suffix, add_special_tokens=False).input_ids
        out = model(input_ids=torch.tensor([prefix_ids]), use_cache=True)
        cache = out.past_key_values
        observations = [{'logits': out.logits[0, -1].float().clone(),
                         'recurrent': cache.layers[0].recurrent_states.float().clone(),
                         'conv': cache.layers[0].conv_states.float().clone()}]
        for token in suffix_ids:
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            observations.append({'logits': out.logits[0, -1].float().clone(),
                                 'recurrent': cache.layers[0].recurrent_states.float().clone(),
                                 'conv': cache.layers[0].conv_states.float().clone()})
        return observations
    rows = []
    for prefix, suffix in CASES:
        restore()
        native = execute(prefix, suffix)
        indices = set_permutation(False)
        rewritten = execute(prefix, suffix)
        set_permutation(True)
        query_only = execute(prefix, suffix)
        def gap(a, b):
            return float((a-b).abs().max())
        rows.append({'prefix': prefix, 'suffix': suffix, 'observations': len(native),
                     'matched_logit_max_abs': max(gap(a['logits'], b['logits']) for a,b in zip(native, rewritten)),
                     'state_permutation_max_abs': max(gap(a['recurrent'][:, :, permutation, :], b['recurrent']) for a,b in zip(native, rewritten)),
                     'conv_permutation_max_abs': max(gap(a['conv'][:, indices, :], b['conv']) for a,b in zip(native, rewritten)),
                     'query_only_logit_max_abs': max(gap(a['logits'], b['logits']) for a,b in zip(native, query_only)),
                     'query_only_state_max_abs': max(gap(a['recurrent'], b['recurrent']) for a,b in zip(native, query_only))})
        print(f'Completed recurrent permutation: {prefix}', flush=True)
    restore()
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
