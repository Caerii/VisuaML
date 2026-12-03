"""Calibrate a source-task direction on separate target-task examples."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_reference_cross_task import COUNTRIES, PREFIXES

ANSWERS = {'carbon': ' C', 'oxygen': ' O', 'iron': ' Fe', 'gold': ' Au', 'silver': ' Ag', 'copper': ' Cu'}
CALIBRATION = ('carbon', 'oxygen')
HELDOUT = ('iron', 'gold', 'silver', 'copper')
DOSES = (0., .25, .5, .75, 1.)


@torch.inference_mode()
def run(path):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True).eval()
    states, base = {}, {}
    for task, subjects in (('capital', COUNTRIES), ('chemistry', tuple(ANSWERS))):
        for i, prefix in enumerate(PREFIXES):
            for subject in subjects:
                prompt = prefix + (f'Question: What is the capital of {subject}? Answer:' if task == 'capital'
                                   else f'Question: What is the chemical symbol for {subject}? Answer:')
                inputs = tok(prompt, return_tensors='pt', add_special_tokens=False)
                if task == 'chemistry':
                    answer = tok.encode(ANSWERS[subject], add_special_tokens=False)
                    if len(answer) != 1 or tok.encode(prompt + ANSWERS[subject], add_special_tokens=False) != inputs.input_ids[0].tolist() + answer:
                        raise ValueError(f'answer tokenization mismatch: {subject}')
                out = model(**inputs, output_hidden_states=True, use_cache=False)
                states[task, i, subject] = out.hidden_states[-1][0, -1].float()
                if task == 'chemistry' and i == 0:
                    base[subject] = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    answer_ids = {subject: tok.encode(answer, add_special_tokens=False)[0] for subject, answer in ANSWERS.items()}
    results = []
    for i in (1, 2):
        vector = torch.stack([states['capital', i, s] - states['capital', 0, s] for s in COUNTRIES]).mean(0)
        def score(subject, dose):
            logits = model.lm_head(states['chemistry', i, subject] - dose * vector)
            lp = F.log_softmax(logits, dim=-1)
            return {'kl': float((base[subject].exp() * (base[subject] - lp)).sum()),
                    'answer_nll': float(-lp[answer_ids[subject]]),
                    'correct_greedy': bool(logits.argmax() == answer_ids[subject])}
        calibration = {str(d): {metric: sum(score(s, d)[metric] for s in CALIBRATION) / len(CALIBRATION)
                                for metric in ('kl', 'answer_nll')} for d in DOSES}
        selected = {metric: min(DOSES, key=lambda d: calibration[str(d)][metric]) for metric in ('kl', 'answer_nll')}
        heldout = {s: {str(d): score(s, d) for d in DOSES} for s in HELDOUT}
        results.append({'prefix': PREFIXES[i], 'calibration': calibration, 'selected': selected, 'heldout': heldout})
    return {'checkpoint': str(path), 'device': 'cpu', 'torch': torch.__version__,
            'source_reference_countries': COUNTRIES, 'calibration_elements': CALIBRATION,
            'heldout_elements': HELDOUT, 'answers': ANSWERS, 'dose_grid': DOSES, 'results': results,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
