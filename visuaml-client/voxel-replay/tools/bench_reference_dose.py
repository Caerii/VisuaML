"""Choose reference subtraction strength on separate calibration countries."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_real_reference_transfer import COUNTRIES, TEMPLATES
from bench_reference_prediction_effect import CAPITALS

DOSES = (0., .25, .5, .75, 1.)


@torch.inference_mode()
def run(path):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True).eval()
    states, base_logp = {}, {}
    for ti, template in enumerate(TEMPLATES):
        for country in COUNTRIES:
            out = model(**tok(template.format(country), return_tensors='pt', add_special_tokens=False),
                        output_hidden_states=True, use_cache=False)
            states[ti, country] = out.hidden_states[-1][0, -1].float()
            if ti == 0:
                base_logp[country] = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    ids = {c: tok.encode(s, add_special_tokens=False) for c, s in CAPITALS.items()}
    if any(len(v) != 1 for v in ids.values()):
        raise ValueError(f'capital is not a single token: {ids}')
    def metrics(ti, country, vector, dose):
        logits = model.lm_head(states[ti, country] - dose * vector)
        lp = F.log_softmax(logits, dim=-1)
        base = base_logp[country]
        result = {'kl_from_base': float((base.exp() * (base - lp)).sum())}
        if country in ids:
            result['correct_greedy'] = bool(logits.argmax() == ids[country][0])
        return result
    results = []
    for ti in range(1, len(TEMPLATES)):
        vector = torch.stack([states[ti, c] - states[0, c] for c in COUNTRIES[:2]]).mean(0)
        calibration = {str(d): sum(metrics(ti, c, vector, d)['kl_from_base'] for c in COUNTRIES[2:4]) / 2 for d in DOSES}
        chosen = min(DOSES, key=lambda d: calibration[str(d)])
        heldout = {c: {str(d): metrics(ti, c, vector, d) for d in DOSES} for c in COUNTRIES[4:]}
        results.append({'template_index': ti, 'calibration_mean_kl': calibration,
                        'chosen_dose': chosen, 'heldout': heldout})
    return {'checkpoint': str(path), 'device': 'cpu', 'torch': torch.__version__,
            'reference_countries': COUNTRIES[:2], 'calibration_countries': COUNTRIES[2:4],
            'heldout_countries': COUNTRIES[4:], 'templates': TEMPLATES, 'dose_grid': DOSES,
            'results': results, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
