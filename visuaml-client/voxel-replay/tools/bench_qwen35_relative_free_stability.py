"""Free-greedy memory perturbations with relative dose and token-margin checks."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import statistics

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

TEXTS = ('A scientist studied the samples carefully before explaining the results to the team. '
         'The group asked several questions about the experiment and discussed what to test next.',
         'The farmer opened the gate at sunrise and led the animals toward a green field. '
         'A neighbor arrived carrying tools and offered to help repair the fence.',
         'During the train journey, a traveler looked out at the mountains and small villages. '
         'She opened a notebook and began to write about the people she had met.',
         'The programmer examined the error message and traced the problem to a missing file. '
         'After checking the configuration, he restarted the program and reviewed the output.')
LAYERS, HEAD, PREFIX, HORIZON = (0, 8, 16), 0, 12, 12
DOSES = (0., .01, .05, .2)


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(4)
    torch.manual_seed(254371)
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
                    raise ValueError('prefix predicts end of sequence immediately')

                def rollout(cache):
                    token, trace = first_token, []
                    for _ in range(HORIZON):
                        out = model(input_ids=torch.tensor([[token]]), past_key_values=cache,
                                    use_cache=True, logits_to_keep=1)
                        cache = out.past_key_values
                        logits = out.logits[0, -1].double().clone()
                        next_token = int(logits.argmax())
                        trace.append({'input': token, 'output': next_token, 'logits': logits,
                                      'operands': tuple(x.detach().clone() for x in captured['operands'])})
                        if next_token == tok.eos_token_id:
                            break
                        token = next_token
                    return trace

                # The direction is sampled before any future rollout.
                state = start.layers[index].recurrent_states[0, HEAD]
                key_direction = torch.randn(state.shape[0], dtype=torch.float64)
                value_direction = torch.randn(state.shape[1], dtype=torch.float64)
                direction = torch.outer(key_direction/key_direction.norm(), value_direction/value_direction.norm())
                state_norm = float(state.norm())
                native = rollout(deepcopy(start))
                for dose in DOSES:
                    modified = deepcopy(start)
                    before = modified.layers[index].recurrent_states[0, HEAD].double().clone()
                    modified.layers[index].recurrent_states[0, HEAD].add_((direction*(state_norm*dose)).float())
                    stored_norm = float((modified.layers[index].recurrent_states[0, HEAD].double()-before).norm())
                    edited = rollout(modified)
                    history_same, comparisons = True, []
                    for step, (a, b) in enumerate(zip(native, edited, strict=False)):
                        history_same = history_same and a['input']==b['input']
                        delta = b['logits']-a['logits']
                        top = torch.topk(a['logits'], 2).values
                        margin = float(top[0]-top[1])
                        spread = float(delta.max()-delta.min())
                        certified = history_same and margin > spread
                        comparisons.append({'step': step, 'same_input_history': history_same,
                            'native_input': a['input'], 'edited_input': b['input'],
                            'native_next': a['output'], 'edited_next': b['output'],
                            'tv': float((a['logits'].softmax(-1)-b['logits'].softmax(-1)).abs().sum()/2),
                            'baseline_margin': margin, 'logit_delta_spread': spread, 'certified_same_next': certified,
                            'operand_max_gap': max(float((x-y).abs().max()) for x,y in zip(a['operands'], b['operands'], strict=True))})
                    rows.append({'text_index': text_index, 'layer': index, 'head': HEAD, 'dose_fraction': dose,
                                 'initial_state_norm': state_norm, 'stored_perturbation_norm': stored_norm,
                                 'prefix_token_ids': ids[0, :PREFIX].tolist(), 'seed_token_id': first_token,
                                 'native_generated_ids': [first_token]+[x['output'] for x in native],
                                 'edited_generated_ids': [first_token]+[x['output'] for x in edited],
                                 'native_text': tok.decode([first_token]+[x['output'] for x in native]),
                                 'edited_text': tok.decode([first_token]+[x['output'] for x in edited]),
                                 'first_divergence_step': next((x['step'] for x in comparisons if x['native_next']!=x['edited_next']), None),
                                 'steps': comparisons})
                print(f'Relative free test text {text_index+1}/{len(TEXTS)}, layer {index} complete', flush=True)
            finally:
                layer.recurrent_gated_delta_rule = original
    summary = {}
    for dose in DOSES:
        selected = [r for r in rows if r['dose_fraction']==dose]
        shared = [s for r in selected for s in r['steps'] if s['same_input_history']]
        summary[str(dose)] = {'cases': len(selected), 'diverged': sum(r['first_divergence_step'] is not None for r in selected),
                              'shared_history_steps': len(shared), 'certified_steps': sum(s['certified_same_next'] for s in shared),
                              'uncertified_matching_steps': sum(not s['certified_same_next'] and s['native_next']==s['edited_next'] for s in shared),
                              'certificate_failures': sum(s['certified_same_next'] and s['native_next']!=s['edited_next'] for s in shared),
                              'median_shared_history_max_tv': statistics.median(max((s['tv'] for s in r['steps'] if s['same_input_history']), default=0.) for r in selected)}
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model / float64 comparisons', 'texts': TEXTS,
            'layers': LAYERS, 'head': HEAD, 'prefix_length': PREFIX, 'max_decode_steps': HORIZON,
            'dose_fractions': DOSES, 'seed': 254371,
            'direction': 'seeded random rank-one direction sampled before future generation',
            'certificate': 'baseline top-two logit margin exceeds maximum minus minimum observed logit change; post-hoc, uses both logits',
            'summary': summary, 'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
