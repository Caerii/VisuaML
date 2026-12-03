"""Check bounded greedy completions after frozen reference corrections."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import bench_reference_answer_calibration as prior
from bench_reference_answer_generation import FULL_ANSWERS

MAX_TOKENS = 12


@torch.inference_mode()
def run(checkpoint, receipt_path):
    frozen = json.loads(receipt_path.read_text(encoding='utf8'))
    if (frozen['checkpoint'] != str(checkpoint)
            or frozen['source_sha256'] != sha256(Path(prior.__file__).read_bytes()).hexdigest()
            or frozen['templates'] != list(prior.TEMPLATES)):
        raise ValueError('Frozen calibration inputs do not match')
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    refs = {}
    for ti, template in enumerate(prior.TEMPLATES):
        for country in prior.COUNTRIES[:2]:
            out = model(**tok(template.format(country), return_tensors='pt', add_special_tokens=False),
                        output_hidden_states=True, use_cache=False)
            refs[ti, country] = out.hidden_states[-1][0, -1].float()
    rows = []
    for spec in frozen['results']:
        ti = spec['template_index']
        vector = torch.stack([refs[ti, c] - refs[0, c] for c in prior.COUNTRIES[:2]]).mean(0)
        for country, answer in FULL_ANSWERS.items():
            tokens = tok(prior.TEMPLATES[ti].format(country), return_tensors='pt', add_special_tokens=False)
            pref = model(**tokens, output_hidden_states=True, use_cache=True)
            state = pref.hidden_states[-1][0, -1].float()
            arms, by_dose = {}, {}
            for name, dose in [('none', 0.), ('distribution', spec['kl_dose']), ('answer', spec['answer_dose'])]:
                if dose not in by_dose:
                    cache = deepcopy(pref.past_key_values)
                    token = int(model.lm_head(state - dose * vector).argmax())
                    generated = []
                    stop = 'limit'
                    for step in range(MAX_TOKENS):
                        if token == tok.eos_token_id:
                            stop = 'eos'
                            break
                        generated.append(token)
                        if '\n' in tok.decode(generated):
                            stop = 'newline'
                            break
                        if step + 1 < MAX_TOKENS:
                            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
                            cache = out.past_key_values
                            token = int(out.logits[0, -1].argmax())
                    text = tok.decode(generated)
                    first_line = text.split('\n', 1)[0].strip().rstrip('.').strip()
                    by_dose[dose] = {'tokens': generated, 'text': text, 'stop': stop,
                                     'first_line': first_line,
                                     'exact_first_line': stop != 'limit' and first_line == answer.strip()}
                arms[name] = {'dose': dose, **by_dose[dose]}
            rows.append({'template_index': ti, 'country': country, 'expected': answer, 'arms': arms})
    return {'checkpoint': str(checkpoint), 'calibration_receipt_sha256': sha256(receipt_path.read_bytes()).hexdigest(),
            'device': 'cpu', 'torch': torch.__version__, 'max_tokens': MAX_TOKENS, 'rows': rows,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('receipt', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint, args.receipt), indent=2) + '\n', encoding='utf8')
