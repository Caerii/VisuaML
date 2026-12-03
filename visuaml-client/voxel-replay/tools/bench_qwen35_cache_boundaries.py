"""Map cached-state dependencies for updates at multiple model depths."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_cache_dependency import LR, PREFIX, SUFFIX


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32,
                                                              local_files_only=True).eval()
    prefix = tok(PREFIX, return_tensors='pt', add_special_tokens=False).input_ids
    suffix = tok(SUFFIX, add_special_tokens=False).input_ids
    layers = model.model.language_model.layers
    cases = [('qkv_8', layers[8].linear_attn.in_proj_qkv.weight, 8),
             ('qkv_16', layers[16].linear_attn.in_proj_qkv.weight, 16),
             ('readout_20', layers[20].linear_attn.out_proj.weight, 21),
             ('last_mlp', layers[23].mlp.down_proj.weight, 24)]
    with torch.no_grad():
        original = model(input_ids=prefix, use_cache=True).past_key_values
    def compare(left, right):
        result = {}
        for i, (a, b) in enumerate(zip(left.layers, right.layers)):
            gaps = {}
            for key in ('recurrent_states', 'conv_states', 'keys', 'values'):
                x, y = getattr(a, key, None), getattr(b, key, None)
                if x is None and y is None:
                    continue
                if x is None or y is None or x.shape != y.shape:
                    raise ValueError(f'cache mismatch: layer {i}, {key}')
                gaps[key] = float((x-y).abs().max())
            result[str(i)] = gaps
        return result
    def decode(cache):
        result = []
        for token in suffix:
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            result.append(out.logits[0, -1].float())
        return result
    results = {}
    for name, parameter, unchanged_layers in cases:
        for p in model.parameters():
            p.requires_grad_(False)
        parameter.requires_grad_(True)
        old = parameter.detach().clone()
        optimizer = torch.optim.Adam([parameter], lr=LR, foreach=False)
        loss = model(input_ids=prefix, labels=prefix, use_cache=False).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        delta = parameter.detach() - old
        with torch.no_grad():
            rebuilt = model(input_ids=prefix, use_cache=True).past_key_values
            gaps = compare(original, rebuilt)
            stale_logits, fresh_logits = decode(deepcopy(original)), decode(rebuilt)
            logit_gap = max(float((a-b).abs().max()) for a,b in zip(stale_logits, fresh_logits))
            greedy_agree = all(a.argmax() == b.argmax() for a,b in zip(stale_logits, fresh_logits))
        changed = [int(i) for i, values in gaps.items() if any(v != 0 for v in values.values())]
        results[name] = {'loss': float(loss.detach()), 'parameter_update_l2': float(delta.norm()),
                         'structurally_unaffected_layers': unchanged_layers,
                         'max_unaffected_cache_gap': max((v for i, values in gaps.items() if int(i) < unchanged_layers
                                                          for v in values.values()), default=0.),
                         'changed_cache_layers': changed, 'cache_components': gaps,
                         'stale_vs_rebuilt_logit_max_abs': logit_gap, 'greedy_tokens_agree': greedy_agree}
        with torch.no_grad():
            parameter.copy_(old)
        print(f'Checked cache boundary: {name}', flush=True)
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'learning_rate': LR, 'prefix': PREFIX, 'suffix': SUFFIX,
            'decode_steps': len(suffix), 'results': results,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
