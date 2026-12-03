"""Test whether prompt corrections learned from capitals transfer to chemistry."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

COUNTRIES = ('Switzerland', 'Denmark')
REFERENCE_ELEMENTS = ('hydrogen', 'helium')
ANSWERS = {'iron': ' Fe', 'gold': ' Au', 'silver': ' Ag', 'copper': ' Cu'}
PREFIXES = ('', 'Please respond. ', 'For a school quiz: ')


@torch.inference_mode()
def run(checkpoint):
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(254207)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    states, bases = {}, {}
    for task, subjects in (('capital', COUNTRIES), ('chemistry', REFERENCE_ELEMENTS + tuple(ANSWERS))):
        for index, prefix in enumerate(PREFIXES):
            for subject in subjects:
                question = (f'Question: What is the capital of {subject}? Answer:' if task == 'capital'
                            else f'Question: What is the chemical symbol for {subject}? Answer:')
                prompt = prefix + question
                inputs = tok(prompt, return_tensors='pt', add_special_tokens=False)
                if subject in ANSWERS:
                    answer_ids = tok.encode(ANSWERS[subject], add_special_tokens=False)
                    if len(answer_ids) != 1 or tok.encode(prompt + ANSWERS[subject], add_special_tokens=False) != inputs.input_ids[0].tolist() + answer_ids:
                        raise ValueError(f'nonseparable answer: {subject}')
                out = model(**inputs, output_hidden_states=True, use_cache=False)
                states[task, index, subject] = out.hidden_states[-1][0, -1].float()
                if task == 'chemistry' and index == 0:
                    bases[subject] = F.log_softmax(out.logits[0, -1].float(), dim=-1)
    answer_ids = {subject: tok.encode(answer, add_special_tokens=False)[0] for subject, answer in ANSWERS.items()}
    cases = []
    for index in (1, 2):
        def direction(task, subjects):
            return torch.stack([states[task, index, s] - states[task, 0, s] for s in subjects]).mean(0)
        source = direction('capital', COUNTRIES)
        local = direction('chemistry', REFERENCE_ELEMENTS)
        transferred = F.normalize(source, dim=0) * local.norm()
        random = F.normalize(torch.randn(source.shape, generator=generator), dim=0) * local.norm()
        vectors = {'none': torch.zeros_like(local), 'cross_task_matched_norm': transferred,
                   'cross_task_raw': source, 'within_task': local, 'random_matched_norm': random}
        results = {}
        for subject in ANSWERS:
            baseline = bases[subject]
            arms = {}
            for name, vector in vectors.items():
                logits = model.lm_head(states['chemistry', index, subject] - vector)
                lp = F.log_softmax(logits, dim=-1)
                arms[name] = {'kl': float((baseline.exp() * (baseline - lp)).sum()),
                              'answer_nll': float(-lp[answer_ids[subject]]),
                              'correct_greedy': bool(logits.argmax() == answer_ids[subject])}
            results[subject] = arms
        cases.append({'prefix': PREFIXES[index], 'cosine': float(F.cosine_similarity(source, local, dim=0)),
                      'source_norm': float(source.norm()), 'local_norm': float(local.norm()), 'heldout': results})
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'device': 'cpu', 'seed': 254207,
            'source_reference_countries': COUNTRIES, 'local_reference_elements': REFERENCE_ELEMENTS,
            'heldout_answers': ANSWERS, 'cases': cases,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
