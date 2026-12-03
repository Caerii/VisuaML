"""Check recurrent-cache margin gradients with central finite differences."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_gradient_vs_random import TEXTS, LAYERS, HEAD, PREFIX


def run(checkpoint):
    torch.set_num_threads(4)
    torch.manual_seed(63280)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    rows = []
    for text_index, text in enumerate(TEXTS[:2]):
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
        with torch.no_grad():
            prefill = model(input_ids=ids[:, :PREFIX], use_cache=True, logits_to_keep=1)
            start, seed = prefill.past_key_values, int(prefill.logits[0, -1].argmax())
            baseline = model(input_ids=torch.tensor([[seed]]), past_key_values=deepcopy(start),
                             use_cache=True, logits_to_keep=1).logits[0, -1].detach()
        winner, rival = torch.topk(baseline, 2).indices.tolist()
        for index in LAYERS:
            cache = deepcopy(start)
            leaf = cache.layers[index].recurrent_states.detach().clone().requires_grad_(True)
            cache.layers[index].recurrent_states = leaf
            for cache_layer in cache.layers:
                if hasattr(cache_layer, 'update_recurrent_state'):
                    cache_layer.update_recurrent_state = lambda state, **kwargs: state
            with torch.enable_grad():
                out = model(input_ids=torch.tensor([[seed]]), past_key_values=cache,
                            use_cache=True, logits_to_keep=1).logits[0, -1]
                gradient = torch.autograd.grad(out[winner]-out[rival], leaf)[0][0, HEAD].detach().double()
            u, _, vh = torch.linalg.svd(gradient, full_matrices=False)
            a, b = torch.randn(gradient.shape[0], dtype=torch.float64), torch.randn(gradient.shape[1], dtype=torch.float64)
            directions = {'gradient': -torch.outer(u[:, 0], vh[0]), 'random': torch.outer(a/a.norm(), b/b.norm())}
            epsilon = float(start.layers[index].recurrent_states[0, HEAD].norm())*.001
            for name, direction in directions.items():
                scores = []
                for sign in (-1., 1.):
                    changed = deepcopy(start)
                    changed.layers[index].recurrent_states[0, HEAD].add_((sign*epsilon*direction).float())
                    with torch.no_grad():
                        logits = model(input_ids=torch.tensor([[seed]]), past_key_values=changed,
                                       use_cache=True, logits_to_keep=1).logits[0, -1]
                    scores.append(float(logits[winner]-logits[rival]))
                analytical = float((gradient*direction).sum())
                numerical = (scores[1]-scores[0])/(2*epsilon)
                rows.append({'text_index': text_index, 'layer': index, 'direction': name, 'epsilon': epsilon,
                             'analytical': analytical, 'central_difference': numerical,
                             'absolute_error': abs(analytical-numerical),
                             'baseline_forward_max_gap': float((out.detach()-baseline).abs().max())})
            print(f'Finite differences text {text_index+1}/2, layer {index} complete', flush=True)
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model / float64 directions', 'rows': rows,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'fixture_sha256': sha256(Path(__file__).with_name('bench_qwen35_gradient_vs_random.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
