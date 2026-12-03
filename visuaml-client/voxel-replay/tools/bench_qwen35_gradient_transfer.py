"""Test whether a source-prompt memory-sensitive direction transfers."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

# Related but distinct source and target texts, specified before the run.
PAIRS = (
    ('The astronomer adjusted a telescope on the roof before the stars appeared. '
     'She checked the lens and recorded the weather in a notebook.',
     'A researcher inspected an observatory instrument before the evening sky grew dark. '
     'He cleaned the glass and described the conditions outside.'),
    ('A musician opened a wooden case and prepared a violin for the rehearsal. '
     'The conductor waited while other players tuned their instruments.',
     'The cellist unpacked an instrument backstage before the evening concert. '
     'Other musicians gathered and warmed up near the conductor.'),
    ('The gardener checked the soil beside a row of young tomato plants. '
     'After the rain stopped, she collected her tools and opened the gate.',
     'A farmer examined seedlings in a greenhouse after a cold rainy night. '
     'He watered the beds and returned the tools to the shed.'),
    ('A mechanic examined the engine before the aircraft left the hangar. '
     'She reviewed the checklist and spoke with the waiting pilot.',
     'The technician inspected a small plane before its scheduled flight. '
     'He checked the instruments and notified the crew about the weather.'),
)
LAYERS, HEAD, PREFIX, HORIZON = (0, 8, 16), 0, 12, 8
DOSES = (.01, .05)


def run(checkpoint):
    torch.set_num_threads(4)
    torch.manual_seed(481761)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def prepare(text):
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
        if ids.shape[1] < PREFIX:
            raise ValueError('prompt too short')
        prefill = model(input_ids=ids[:, :PREFIX], use_cache=True, logits_to_keep=1)
        seed = int(prefill.logits[0, -1].argmax())
        if seed == tok.eos_token_id:
            raise ValueError('prefix immediately predicts EOS')
        return ids[:, :PREFIX], prefill.past_key_values, seed

    @torch.no_grad()
    def rollout(start, seed):
        token, trace = seed, []
        for _ in range(HORIZON):
            out = model(input_ids=torch.tensor([[token]]), past_key_values=start,
                        use_cache=True, logits_to_keep=1)
            start = out.past_key_values
            logits = out.logits[0, -1].float().clone()
            token = int(logits.argmax())
            trace.append({'output': token, 'logits': logits})
            if token == tok.eos_token_id:
                break
        return trace

    def gradient(cache, seed, index, baseline):
        work = deepcopy(cache)
        leaf = work.layers[index].recurrent_states.detach().clone().requires_grad_(True)
        work.layers[index].recurrent_states = leaf
        for cache_layer in work.layers:
            if hasattr(cache_layer, 'update_recurrent_state'):
                cache_layer.update_recurrent_state = lambda state, **kwargs: state
        top = torch.topk(baseline, 2).indices.tolist()
        with torch.enable_grad():
            logits = model(input_ids=torch.tensor([[seed]]), past_key_values=work,
                           use_cache=True, logits_to_keep=1).logits[0, -1]
            grad = torch.autograd.grad(logits[top[0]]-logits[top[1]], leaf)[0][0, HEAD].detach().double()
        gap = float((logits.detach()-baseline).abs().max())
        u, _, vh = torch.linalg.svd(grad, full_matrices=False)
        return grad, -torch.outer(u[:, 0], vh[0]), top, gap

    rows = []
    for pair_index, (source_text, target_text) in enumerate(PAIRS):
        source_ids, source_cache, source_seed = prepare(source_text)
        target_ids, target_cache, target_seed = prepare(target_text)
        if torch.equal(source_ids, target_ids):
            raise ValueError('source and target prefixes must differ')
        source_native = rollout(deepcopy(source_cache), source_seed)
        target_native = rollout(deepcopy(target_cache), target_seed)
        for index in LAYERS:
            # Random control sampled before either source or target gradient.
            state = target_cache.layers[index].recurrent_states[0, HEAD]
            a = torch.randn(state.shape[0], dtype=torch.float64)
            b = torch.randn(state.shape[1], dtype=torch.float64)
            random = torch.outer(a/a.norm(), b/b.norm())
            _, transfer, _, source_gap = gradient(source_cache, source_seed, index, source_native[0]['logits'])
            target_gradient, oracle, top, target_gap = gradient(target_cache, target_seed, index, target_native[0]['logits'])
            source_target_cosine = float((transfer*oracle).sum())
            state_norm = float(state.norm())
            baseline_margin = float(target_native[0]['logits'][top[0]]-target_native[0]['logits'][top[1]])
            sham = rollout(deepcopy(target_cache), target_seed)
            sham_exact = ([x['output'] for x in sham] == [x['output'] for x in target_native]
                          and all(torch.equal(x['logits'], y['logits']) for x,y in zip(sham, target_native, strict=True)))
            for dose in DOSES:
                for name, direction in (('transferred', transfer), ('local_gradient', oracle), ('random', random)):
                    cache = deepcopy(target_cache)
                    before = cache.layers[index].recurrent_states[0, HEAD].double().clone()
                    cache.layers[index].recurrent_states[0, HEAD].add_((direction*(dose*state_norm)).float())
                    delta = cache.layers[index].recurrent_states[0, HEAD].double()-before
                    edited = rollout(cache, target_seed)
                    margin = float(edited[0]['logits'][top[0]]-edited[0]['logits'][top[1]])
                    first_diff = next((i for i,(x,y) in enumerate(zip(target_native, edited, strict=False))
                                       if x['output'] != y['output']), None)
                    rows.append({'pair_index': pair_index, 'layer': index, 'head': HEAD, 'arm': name,
                                 'dose_fraction': dose, 'state_norm': state_norm, 'stored_delta_norm': float(delta.norm()),
                                 'source_target_direction_cosine': source_target_cosine,
                                 'target_linear_margin_change': float((target_gradient*delta).sum()),
                                 'observed_margin_change': margin-baseline_margin, 'baseline_margin': baseline_margin,
                                 'first_step_flip': edited[0]['output']!=target_native[0]['output'],
                                 'first_divergence_step': first_diff, 'sham_exact': sham_exact,
                                 'source_gradient_forward_gap': source_gap, 'target_gradient_forward_gap': target_gap,
                                 'source_prefix_ids': source_ids[0].tolist(), 'target_prefix_ids': target_ids[0].tolist(),
                                 'target_seed_token': target_seed,
                                 'target_native_generated_ids': [target_seed]+[x['output'] for x in target_native],
                                 'target_edited_generated_ids': [target_seed]+[x['output'] for x in edited]})
            print(f'Direction transfer pair {pair_index+1}/{len(PAIRS)}, layer {index} complete', flush=True)
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model/gradient, float64 direction', 'pairs': PAIRS,
            'layers': LAYERS, 'head': HEAD, 'prefix_length': PREFIX, 'max_decode_steps': HORIZON,
            'dose_fractions': DOSES, 'seed': 481761,
            'arms': 'source gradient transferred unchanged; target local first-order gradient; independent random rank-one',
            'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
