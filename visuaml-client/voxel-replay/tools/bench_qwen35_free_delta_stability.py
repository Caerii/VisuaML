"""Measure free-greedy decoding after live recurrent-memory perturbations."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

TEXTS = ('A field researcher crossed the marsh before sunrise and wrote notes about the birds. '
         'She carefully checked the instruments beside the water and then described what happened next.',
         'A watchmaker opened the wooden case and examined the worn gears under a lamp. '
         'After preparing the tools, he inspected the spring and explained what he found.')
LAYERS, HEAD, PREFIX, HORIZON = (0, 8, 16), 0, 12, 16
DOSES = (0., .1, .5, 2.)


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(4)
    torch.manual_seed(78143)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    rows = []
    for text_index, text in enumerate(TEXTS):
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
        if ids.shape[1] < PREFIX:
            raise ValueError('prompt shorter than prefix')
        for index in LAYERS:
            layer = model.model.language_model.layers[index].linear_attn
            original = layer.recurrent_gated_delta_rule
            captured = {}
            def capture(q, k, v, **kwargs):
                captured['operands'] = tuple(x.detach().clone() for x in (q, k, v, kwargs['g'], kwargs['beta']))
                return original(q, k, v, **kwargs)
            layer.recurrent_gated_delta_rule = capture
            try:
                prefill = model(input_ids=ids[:, :PREFIX], use_cache=True, logits_to_keep=1)
                start, first_token = prefill.past_key_values, int(prefill.logits[0, -1].argmax())
                if first_token == tok.eos_token_id:
                    raise ValueError('prefix immediately predicts end of sequence')

                def rollout(cache):
                    token = first_token
                    trajectory = []
                    for _ in range(HORIZON):
                        out = model(input_ids=torch.tensor([[token]]), past_key_values=cache,
                                    use_cache=True, logits_to_keep=1)
                        cache = out.past_key_values
                        logits = out.logits[0, -1].double().clone()
                        next_token = int(logits.argmax())
                        trajectory.append({'input': token, 'output': next_token, 'logits': logits,
                                           'state': cache.layers[index].recurrent_states[0, HEAD].clone(),
                                           'operands': tuple(x.detach().clone() for x in captured['operands'])})
                        if next_token == tok.eos_token_id:
                            break
                        token = next_token
                    return trajectory

                native = rollout(deepcopy(start))
                first_key = native[0]['operands'][1][0, 0, HEAD].double()
                first_key /= (first_key.square().sum()+1e-6).sqrt()
                random = torch.randn_like(first_key)
                orth = random-first_key*(random@first_key)/(first_key@first_key)
                value_dir = torch.randn(native[0]['state'].shape[-1], dtype=torch.float64)
                direction = torch.outer(orth/orth.norm(), value_dir/value_dir.norm())
                state_norm = float(start.layers[index].recurrent_states[0, HEAD].norm())
                for dose in DOSES:
                    edited = deepcopy(start)
                    before = edited.layers[index].recurrent_states[0, HEAD].double().clone()
                    edited.layers[index].recurrent_states[0, HEAD].add_((direction*dose).float())
                    initial_diff = edited.layers[index].recurrent_states[0, HEAD].double()-before
                    altered = rollout(edited)
                    compared = []
                    same_inputs = True
                    predicted = initial_diff.clone()
                    for step, (a, b) in enumerate(zip(native, altered, strict=False)):
                        same_inputs = same_inputs and a['input'] == b['input']
                        tv = float((a['logits'].softmax(-1)-b['logits'].softmax(-1)).abs().sum()/2)
                        operand_gap = max(float((x-y).abs().max()) for x, y in zip(a['operands'], b['operands'], strict=True))
                        actual = b['state'].double()-a['state'].double()
                        prediction_error = None
                        if same_inputs:
                            key = a['operands'][1][0, 0, HEAD].double()
                            key /= (key.square().sum()+1e-6).sqrt()
                            beta, decay = float(a['operands'][4][0, 0, HEAD]), float(a['operands'][3][0, 0, HEAD].double().exp())
                            predicted = decay*(predicted-beta*torch.outer(key, key@predicted))
                            prediction_error = float((predicted-actual).abs().max())
                        compared.append({'step': step, 'same_input_history': same_inputs,
                                         'native_input': a['input'], 'edited_input': b['input'],
                                         'native_next': a['output'], 'edited_next': b['output'],
                                         'total_variation': tv, 'operand_max_gap': operand_gap,
                                         'state_difference_norm': float(actual.norm()),
                                         'fixed_stream_prediction_error': prediction_error})
                    first_diff = next((x['step'] for x in compared if x['native_next'] != x['edited_next']), None)
                    rows.append({'text_index': text_index, 'layer': index, 'head': HEAD, 'dose': dose,
                                 'native_initial_state_norm': state_norm, 'stored_perturbation_norm': float(initial_diff.norm()),
                                 'seed_token_id': first_token, 'native_generated_ids': [first_token]+[x['output'] for x in native],
                                 'edited_generated_ids': [first_token]+[x['output'] for x in altered],
                                 'native_text': tok.decode([first_token]+[x['output'] for x in native]),
                                 'edited_text': tok.decode([first_token]+[x['output'] for x in altered]),
                                 'first_output_divergence_step': first_diff, 'steps': compared})
                print(f'Free-greedy text {text_index+1}/{len(TEXTS)}, layer {index} complete', flush=True)
            finally:
                layer.recurrent_gated_delta_rule = original
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model / float64 comparison', 'texts': TEXTS,
            'layers': LAYERS, 'head': HEAD, 'prefix': PREFIX, 'max_decode_steps': HORIZON,
            'doses': DOSES, 'seed': 78143,
            'direction': 'rank-one perturbation orthogonal to the first future key; selected with hindsight',
            'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
