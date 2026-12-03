"""Compare equal-dose gradient-selected and random recurrent-memory edits."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

TEXTS = ('At the train station a musician opened a violin case and carefully tuned the strings. '
         'Travelers paused nearby while an announcement sounded over the platform.',
         'The gardener examined the young plants after a night of heavy rain. '
         'She removed a fallen branch and checked the path leading to the greenhouse.',
         'A librarian placed the newly returned books on a cart beside the desk. '
         'Later a visitor asked for a map of the city and directions to the museum.',
         'Before the race, a cyclist adjusted the brakes and filled a bottle with water. '
         'The other riders gathered near the starting line and waited for the signal.')
LAYERS, HEAD, PREFIX, HORIZON = (0, 8, 16), 0, 12, 8
DOSES = (.01, .05, .2)


def run(checkpoint):
    torch.set_num_threads(4)
    torch.manual_seed(51927)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    rows = []
    for text_index, text in enumerate(TEXTS):
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
        if ids.shape[1] < PREFIX:
            raise ValueError('prompt too short')
        with torch.no_grad():
            prefill = model(input_ids=ids[:, :PREFIX], use_cache=True, logits_to_keep=1)
        start, seed_token = prefill.past_key_values, int(prefill.logits[0, -1].argmax())
        if seed_token == tok.eos_token_id:
            raise ValueError('prefix immediately predicts EOS')

        @torch.no_grad()
        def rollout(cache):
            token, trace = seed_token, []
            for _ in range(HORIZON):
                out = model(input_ids=torch.tensor([[token]]), past_key_values=cache,
                            use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                logits = out.logits[0, -1].float().clone()
                next_token = int(logits.argmax())
                trace.append({'input': token, 'output': next_token, 'logits': logits})
                if next_token == tok.eos_token_id:
                    break
                token = next_token
            return trace

        native = rollout(deepcopy(start))
        winner, rival = torch.topk(native[0]['logits'], 2).indices.tolist()
        baseline_margin = float(native[0]['logits'][winner]-native[0]['logits'][rival])
        for index in LAYERS:
            state_norm = float(start.layers[index].recurrent_states[0, HEAD].norm())
            # Sample the matched random direction before computing the gradient.
            rng_a = torch.randn(start.layers[index].recurrent_states.shape[-2], dtype=torch.float64)
            rng_b = torch.randn(start.layers[index].recurrent_states.shape[-1], dtype=torch.float64)
            random_dir = torch.outer(rng_a/rng_a.norm(), rng_b/rng_b.norm())
            gradient_cache = deepcopy(start)
            leaf = gradient_cache.layers[index].recurrent_states.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                # For this one-step gradient, future cache storage is irrelevant.
                # Avoid DynamicCache overwriting tensors needed by autograd.
                gradient_cache.layers[index].recurrent_states = leaf
                for cache_layer in gradient_cache.layers:
                    if hasattr(cache_layer, 'update_recurrent_state'):
                        cache_layer.update_recurrent_state = lambda state, **kwargs: state
                out = model(input_ids=torch.tensor([[seed_token]]), past_key_values=gradient_cache,
                            use_cache=True, logits_to_keep=1)
                grad_logits = out.logits[0, -1]
                objective = grad_logits[winner]-grad_logits[rival]
                gradient = torch.autograd.grad(objective, leaf)[0][0, HEAD].detach().double()
            clean_gradient_forward_gap = float((grad_logits.detach()-native[0]['logits']).abs().max())
            u, singular, vh = torch.linalg.svd(gradient, full_matrices=False)
            adversarial_dir = -torch.outer(u[:, 0], vh[0])
            directions = {'gradient': adversarial_dir, 'random': random_dir}
            # A fresh cache copy with no write is an exact replay control.
            sham = rollout(deepcopy(start))
            sham_exact = ([x['output'] for x in sham] == [x['output'] for x in native]
                          and all(torch.equal(a['logits'], b['logits']) for a,b in zip(native, sham, strict=True)))
            for dose in DOSES:
                for name, direction in directions.items():
                    cache = deepcopy(start)
                    before = cache.layers[index].recurrent_states[0, HEAD].double().clone()
                    cache.layers[index].recurrent_states[0, HEAD].add_((direction*(state_norm*dose)).float())
                    delta = cache.layers[index].recurrent_states[0, HEAD].double()-before
                    linear_prediction = float((gradient*delta).sum())
                    edited = rollout(cache)
                    margin = float(edited[0]['logits'][winner]-edited[0]['logits'][rival])
                    compared = list(zip(native, edited, strict=False))
                    first_divergence = next((i for i,(a,b) in enumerate(compared) if a['output']!=b['output']), None)
                    rows.append({'text_index': text_index, 'layer': index, 'head': HEAD, 'direction': name,
                                 'dose_fraction': dose, 'state_norm': state_norm, 'stored_delta_norm': float(delta.norm()),
                                 'baseline_margin': baseline_margin, 'initial_gradient_forward_gap': clean_gradient_forward_gap,
                                 'gradient_frobenius_norm': float(gradient.norm()), 'largest_singular_value': float(singular[0]),
                                 'linear_margin_change': linear_prediction, 'observed_margin_change': margin-baseline_margin,
                                 'first_step_greedy_flip': edited[0]['output']!=native[0]['output'],
                                 'first_divergence_step': first_divergence, 'sham_exact': sham_exact,
                                 'prefix_token_ids': ids[0, :PREFIX].tolist(), 'seed_token_id': seed_token,
                                 'winner_id': winner, 'rival_id': rival,
                                 'native_generated_ids': [seed_token]+[x['output'] for x in native],
                                 'edited_generated_ids': [seed_token]+[x['output'] for x in edited],
                                 'native_text': tok.decode([seed_token]+[x['output'] for x in native]),
                                 'edited_text': tok.decode([seed_token]+[x['output'] for x in edited])})
            print(f'Gradient-vs-random text {text_index+1}/{len(TEXTS)}, layer {index} complete', flush=True)
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model/gradient; float64 direction and comparison', 'texts': TEXTS,
            'layers': LAYERS, 'head': HEAD, 'prefix_length': PREFIX, 'max_decode_steps': HORIZON,
            'dose_fractions': DOSES, 'seed': 51927,
            'gradient_objective': 'clean greedy winner logit minus its clean runner-up after the shared first token',
            'selection': 'negative top singular rank-one gradient direction versus independent rank-one random direction',
            'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
