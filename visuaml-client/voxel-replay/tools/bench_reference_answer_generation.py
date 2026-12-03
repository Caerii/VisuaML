"""Replay frozen correction doses and score all tokens of capital answers."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import bench_reference_answer_calibration as prior

FULL_ANSWERS = {'Canada': ' Ottawa', 'Mexico': ' Mexico City', 'Australia': ' Canberra', 'Netherlands': ' Amsterdam'}


@torch.inference_mode()
def run(checkpoint, receipt_path):
    frozen = json.loads(receipt_path.read_text(encoding='utf8'))
    if frozen['checkpoint'] != str(checkpoint) or frozen['source_sha256'] != sha256(Path(prior.__file__).read_bytes()).hexdigest():
        raise ValueError('Checkpoint or calibration source differs from the frozen receipt')
    if frozen['templates'] != list(prior.TEMPLATES):
        raise ValueError('Prompt templates differ from calibration')
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    references = {}
    for ti, template in enumerate(prior.TEMPLATES):
        for country in prior.COUNTRIES[:2]:
            result = model(**tok(template.format(country), return_tensors='pt', add_special_tokens=False),
                           output_hidden_states=True, use_cache=False)
            references[ti, country] = result.hidden_states[-1][0, -1].float()
    rows = []
    for spec in frozen['results']:
        ti = spec['template_index']
        vector = torch.stack([references[ti, c] - references[0, c] for c in prior.COUNTRIES[:2]]).mean(0)
        for country, answer in FULL_ANSWERS.items():
            prompt = prior.TEMPLATES[ti].format(country)
            ids = tok(prompt, return_tensors='pt', add_special_tokens=False)
            expected = tok.encode(answer, add_special_tokens=False)
            if tok.encode(prompt + answer, add_special_tokens=False) != ids.input_ids[0].tolist() + expected:
                raise ValueError(f'answer boundary mismatch: {country}')
            pref = model(**ids, output_hidden_states=True, use_cache=True)
            state = pref.hidden_states[-1][0, -1].float()
            arms = {}
            for name, dose in [('none', 0.), ('distribution', spec['kl_dose']), ('answer', spec['answer_dose'])]:
                cache = deepcopy(pref.past_key_values)
                token = int(model.lm_head(state - dose * vector).argmax())
                generated = [token]
                for _ in expected[1:]:
                    out = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
                    cache = out.past_key_values
                    token = int(out.logits[0, -1].argmax())
                    generated.append(token)
                arms[name] = {'dose': dose, 'tokens': generated, 'text': tok.decode(generated),
                              'exact_target_length': generated == expected}
            rows.append({'template_index': ti, 'country': country, 'expected_tokens': expected,
                         'expected': answer, 'arms': arms})
    return {'checkpoint': str(checkpoint), 'calibration_receipt_sha256': sha256(receipt_path.read_bytes()).hexdigest(),
            'device': 'cpu', 'torch': torch.__version__, 'rows': rows,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('receipt', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint, args.receipt), indent=2) + '\n', encoding='utf8')
