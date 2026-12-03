"""Measure transfer of prompt-induced hidden-state changes across countries."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


COUNTRIES = ('France', 'Italy', 'Japan', 'China', 'Germany', 'Austria', 'Greece', 'Egypt')
TEMPLATES = (
    'The country is {}. The capital city is',
    'For a geography quiz, the country is {}. The capital city is',
    'During a lesson, the country is {}. The capital city is',
    'Please answer carefully. The country is {}. The capital city is',
)


@torch.inference_mode()
def run(model_path):
    start = time.perf_counter()
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True).eval()
    layers = (1, 3, 5, 6)
    states = {}
    for ti, template in enumerate(TEMPLATES):
        for country in COUNTRIES:
            ids = tokenizer(template.format(country), return_tensors='pt', add_special_tokens=False)
            out = model(**ids, output_hidden_states=True, use_cache=False)
            states[ti, country] = {layer: out.hidden_states[layer][0, -1].float().clone() for layer in layers}
    results = {}
    for ti in range(1, len(TEMPLATES)):
        per_layer = {}
        for layer in layers:
            delta = {country: states[ti, country][layer] - states[0, country][layer] for country in COUNTRIES}
            estimate = torch.stack([delta[c] for c in COUNTRIES[:4]]).mean(0)
            other_ti = ti % (len(TEMPLATES) - 1) + 1
            mismatched = torch.stack([
                states[other_ti, c][layer] - states[0, c][layer] for c in COUNTRIES[:4]
            ]).mean(0)
            targets = torch.stack([delta[c] for c in COUNTRIES[4:]])
            residual = targets - estimate
            mean_norm = targets.norm(dim=-1).mean()
            mean_resid = residual.norm(dim=-1).mean()
            cosine = F.cosine_similarity(targets, estimate.unsqueeze(0), dim=-1)
            per_layer[str(layer)] = {
                'heldout_target_shift_norms': targets.norm(dim=-1).tolist(),
                'residual_shift_norms': residual.norm(dim=-1).tolist(),
                'mean_residual_over_mean_raw': float(mean_resid / mean_norm),
                'mismatched_reference_residual_ratio': float((targets - mismatched).norm(dim=-1).mean() / mean_norm),
                'heldout_cosines': cosine.tolist(),
            }
        results[str(ti)] = per_layer
    return {'model': str(model_path), 'device': 'cpu', 'torch': torch.__version__,
            'reference_countries': COUNTRIES[:4], 'heldout_countries': COUNTRIES[4:],
            'templates': TEMPLATES, 'hidden_state_indices': layers,
            'results': results, 'elapsed_seconds': time.perf_counter() - start,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
