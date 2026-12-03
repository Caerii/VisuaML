"""Test whether reference subtraction restores held-out next-token predictions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_real_reference_transfer import COUNTRIES, TEMPLATES


CAPITALS = {'Germany': ' Berlin', 'Austria': ' Vienna', 'Greece': ' Athens', 'Egypt': ' Cairo'}


@torch.inference_mode()
def run(path):
    torch.set_num_threads(4)
    torch.manual_seed(867431)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True).eval()
    states, logits = {}, {}
    for ti, template in enumerate(TEMPLATES):
        for country in COUNTRIES:
            tokens = tokenizer(template.format(country), return_tensors='pt', add_special_tokens=False)
            out = model(**tokens, output_hidden_states=True, use_cache=False)
            states[ti, country] = out.hidden_states[-1][0, -1].float()
            logits[ti, country] = out.logits[0, -1].float()
            assert torch.allclose(model.lm_head(states[ti, country]), logits[ti, country], atol=1e-5, rtol=1e-5)
    ids = {c: tokenizer.encode(s, add_special_tokens=False) for c, s in CAPITALS.items()}
    if any(len(x) != 1 for x in ids.values()):
        raise ValueError(f'capital is not a single token: {ids}')
    rows = []
    for ti in range(1, len(TEMPLATES)):
        other = ti % (len(TEMPLATES) - 1) + 1
        reference = torch.stack([states[ti, c] - states[0, c] for c in COUNTRIES[:4]]).mean(0)
        mismatch = torch.stack([states[other, c] - states[0, c] for c in COUNTRIES[:4]]).mean(0)
        random = F.normalize(torch.randn_like(reference), dim=0) * reference.norm()
        for country in COUNTRIES[4:]:
            original = logits[0, country]
            base_logp = F.log_softmax(original, dim=-1)
            base_prob = base_logp.exp()
            actual = states[ti, country] - states[0, country]
            arms = {'unmodified': torch.zeros_like(reference), 'reference': reference,
                    'mismatched_reference': mismatch, 'random_same_norm': random,
                    'oracle_target_shift': actual}
            metrics = {}
            for name, correction in arms.items():
                prediction = model.lm_head(states[ti, country] - correction)
                logp = F.log_softmax(prediction, dim=-1)
                token = ids[country][0]
                metrics[name] = {'kl_from_base': float((base_prob * (base_logp - logp)).sum()),
                                 'capital_probability': float(logp[token].exp()),
                                 'greedy_token': int(prediction.argmax()),
                                 'correct_greedy': bool(prediction.argmax() == token)}
            rows.append({'template_index': ti, 'country': country, 'capital_token_id': ids[country][0],
                         'base_correct_greedy': bool(original.argmax() == ids[country][0]), 'arms': metrics})
    return {'checkpoint': str(path), 'device': 'cpu', 'torch': torch.__version__,
            'reference_countries': COUNTRIES[:4], 'heldout_countries': COUNTRIES[4:],
            'templates': TEMPLATES, 'seed': 867431, 'rows': rows,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
