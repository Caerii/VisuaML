"""Compare answer-aware and distribution-matching correction selection."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

COUNTRIES = ('Switzerland', 'Denmark', 'Belgium', 'Turkey', 'Canada', 'Mexico', 'Australia', 'Netherlands')
ANSWERS = {'Belgium': ' Brussels', 'Turkey': ' Ankara', 'Canada': ' Ottawa', 'Mexico': ' Mexico',
           'Australia': ' Canberra', 'Netherlands': ' Amsterdam'}
TEMPLATES = ('Question: What is the capital of {}? Answer:',
             'Please respond. Question: What is the capital of {}? Answer:',
             'Geography test. Question: What is the capital of {}? Answer:',
             'For a school quiz: Question: What is the capital of {}? Answer:')
DOSES = (0., .25, .5, .75, 1.)


@torch.inference_mode()
def run(path):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True).eval()
    states, base = {}, {}
    for ti, template in enumerate(TEMPLATES):
        for country in COUNTRIES:
            prompt = template.format(country)
            tokens = tok(prompt, return_tensors='pt', add_special_tokens=False)
            if country in ANSWERS:
                continuation = tok.encode(ANSWERS[country], add_special_tokens=False)
                if len(continuation) != 1 or tok.encode(prompt + ANSWERS[country], add_special_tokens=False) != tokens.input_ids[0].tolist() + continuation:
                    raise ValueError(f'not a single separable answer token: {country}')
            out = model(**tokens, output_hidden_states=True, use_cache=False)
            states[ti, country] = out.hidden_states[-1][0, -1].float()
            if ti == 0:
                base[country] = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    ids = {c: tok.encode(a, add_special_tokens=False)[0] for c, a in ANSWERS.items()}
    def score(ti, country, vector, dose):
        logits = model.lm_head(states[ti, country] - dose * vector)
        lp = F.log_softmax(logits, dim=-1)
        original = base[country]
        return {'kl': float((original.exp() * (original - lp)).sum()),
                'answer_nll': float(-lp[ids[country]]),
                'correct_greedy': bool(logits.argmax() == ids[country])}
    results = []
    for ti in range(1, len(TEMPLATES)):
        vector = torch.stack([states[ti, c] - states[0, c] for c in COUNTRIES[:2]]).mean(0)
        calibration = {str(d): {metric: sum(score(ti, c, vector, d)[metric] for c in COUNTRIES[2:4]) / 2
                                for metric in ('kl', 'answer_nll')} for d in DOSES}
        kl_dose = min(DOSES, key=lambda d: calibration[str(d)]['kl'])
        answer_dose = min(DOSES, key=lambda d: calibration[str(d)]['answer_nll'])
        heldout = {c: {str(d): score(ti, c, vector, d) for d in DOSES} for c in COUNTRIES[4:]}
        results.append({'template_index': ti, 'calibration': calibration, 'kl_dose': kl_dose,
                        'answer_dose': answer_dose, 'heldout': heldout})
    return {'checkpoint': str(path), 'device': 'cpu', 'torch': torch.__version__,
            'reference_countries': COUNTRIES[:2], 'calibration_countries': COUNTRIES[2:4],
            'heldout_countries': COUNTRIES[4:], 'answers': ANSWERS, 'templates': TEMPLATES,
            'dose_grid': DOSES, 'results': results,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
