"""Compare cache freshness after upstream and final-output parameter updates."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

PREFIX = 'The archive code is red moon.'
SUFFIX = ' The code was'
LR = .0001


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32,
                                                              local_files_only=True).eval()
    prefix = tok(PREFIX, return_tensors='pt', add_special_tokens=False).input_ids
    suffix = tok(SUFFIX, add_special_tokens=False).input_ids
    final_norm = model.model.language_model.norm.weight
    early_qkv = model.model.language_model.layers[0].linear_attn.in_proj_qkv.weight
    snapshots = {'final_norm': final_norm.detach().clone(), 'early_qkv': early_qkv.detach().clone()}
    with torch.no_grad():
        original_cache = model(input_ids=prefix, use_cache=True).past_key_values
    def cache_differences(a, b):
        results = {}
        for i, (left, right) in enumerate(zip(a.layers, b.layers)):
            for name in ('recurrent_states', 'conv_states', 'keys', 'values'):
                x, y = getattr(left, name, None), getattr(right, name, None)
                if x is None and y is None:
                    continue
                if x is None or y is None or x.shape != y.shape:
                    raise ValueError(f'cache structure mismatch: layer {i}, {name}')
                results[f'{i}:{name}'] = float((x-y).abs().max())
        return results
    def decode(cache):
        outputs = []
        for token in suffix:
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            outputs.append(out.logits[0, -1].float())
        return outputs
    results = {}
    for name, parameter in (('final_norm', final_norm), ('early_qkv', early_qkv)):
        for p in model.parameters():
            p.requires_grad_(False)
        parameter.requires_grad_(True)
        opt = torch.optim.Adam([parameter], lr=LR, foreach=False)
        loss = model(input_ids=prefix, labels=prefix, use_cache=False).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        delta = parameter.detach() - snapshots[name]
        with torch.no_grad():
            rebuilt = model(input_ids=prefix, use_cache=True).past_key_values
            differences = cache_differences(original_cache, rebuilt)
            stale_outputs = decode(deepcopy(original_cache))
            rebuilt_outputs = decode(rebuilt)
            max_logit_gap = max(float((a-b).abs().max()) for a,b in zip(stale_outputs, rebuilt_outputs))
            greedy_agree = all(a.argmax() == b.argmax() for a,b in zip(stale_outputs, rebuilt_outputs))
        results[name] = {'loss': float(loss.detach()), 'parameter_update_l2': float(delta.norm()),
                         'parameter_update_max_abs': float(delta.abs().max()),
                         'cache_components': differences,
                         'max_cache_abs_gap': max(differences.values()),
                         'stale_vs_rebuilt_logit_max_abs': max_logit_gap,
                         'greedy_tokens_agree': greedy_agree}
        with torch.no_grad():
            parameter.copy_(snapshots[name])
        print(f'Checked cache dependency: {name}', flush=True)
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
