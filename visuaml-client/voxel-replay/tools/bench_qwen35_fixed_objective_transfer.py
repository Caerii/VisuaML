"""Transfer a fixed factual-token margin direction across prompt paraphrases."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

# Fixed before observing results. Each pair has the same answer contrast.
CASES = (
    ('The capital city of France is', "France's capital city is", ' Paris', ' Rome'),
    ('The capital city of Italy is', "Italy's capital city is", ' Rome', ' Paris'),
    ('The capital city of Japan is', "Japan's capital city is", ' Tokyo', ' Kyoto'),
    ('The capital city of Germany is', "Germany's capital city is", ' Berlin', ' Munich'),
)
GUARD = 'The color of a ripe banana is'
GUARD_ANSWER = ' yellow'
LAYERS, HEAD, HORIZON, DOSES = (8, 16), 0, 5, (.01, .05)


def run(checkpoint):
    torch.set_num_threads(4)
    torch.manual_seed(98613)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def single(text):
        ids = tok(text, add_special_tokens=False).input_ids
        if len(ids) != 1:
            raise ValueError(f'expected a single token for {text!r}, got {ids}')
        return ids[0]

    @torch.no_grad()
    def prepare(text):
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
        if ids.shape[1] < 2:
            raise ValueError('prompt too short')
        start = model(input_ids=ids[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
        return ids, start, int(ids[0, -1])

    @torch.no_grad()
    def rollout(cache, seed):
        token, trace = seed, []
        for _ in range(HORIZON):
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache,
                        use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            logits = out.logits[0, -1].float().clone()
            token = int(logits.argmax())
            trace.append({'output': token, 'logits': logits})
            if token == tok.eos_token_id:
                break
        return trace

    def direction(cache, seed, index, positive, negative, baseline):
        work = deepcopy(cache)
        leaf = work.layers[index].recurrent_states.detach().clone().requires_grad_(True)
        work.layers[index].recurrent_states = leaf
        for cache_layer in work.layers:
            if hasattr(cache_layer, 'update_recurrent_state'):
                cache_layer.update_recurrent_state = lambda state, **kwargs: state
        with torch.enable_grad():
            logits = model(input_ids=torch.tensor([[seed]]), past_key_values=work,
                           use_cache=True, logits_to_keep=1).logits[0, -1]
            grad = torch.autograd.grad(logits[positive]-logits[negative], leaf)[0][0, HEAD].detach().double()
        u, _, vh = torch.linalg.svd(grad, full_matrices=False)
        return grad, torch.outer(u[:, 0], vh[0]), float((logits.detach()-baseline).abs().max())

    guard_answer = single(GUARD_ANSWER)
    _, guard_cache, guard_seed = prepare(GUARD)
    guard_native = rollout(deepcopy(guard_cache), guard_seed)
    rows = []
    for case_index, (source_text, target_text, answer, rival) in enumerate(CASES):
        positive, negative = single(answer), single(rival)
        for prompt in (source_text, target_text):
            prompt_ids = tok(prompt, add_special_tokens=False).input_ids
            if any(tok(prompt+suffix, add_special_tokens=False).input_ids != prompt_ids + [token]
                   for suffix, token in ((answer, positive), (rival, negative))):
                raise ValueError(f'candidate tokenization does not align with prompt {prompt!r}')
        source_ids, source_cache, source_seed = prepare(source_text)
        target_ids, target_cache, target_seed = prepare(target_text)
        source_native = rollout(deepcopy(source_cache), source_seed)
        target_native = rollout(deepcopy(target_cache), target_seed)
        target_logits = target_native[0]['logits']
        base_margin = float(target_logits[positive]-target_logits[negative])
        sham = rollout(deepcopy(target_cache), target_seed)
        sham_exact = ([x['output'] for x in sham] == [x['output'] for x in target_native]
                      and all(torch.equal(x['logits'], y['logits']) for x,y in zip(sham, target_native, strict=True)))
        for index in LAYERS:
            state = target_cache.layers[index].recurrent_states[0, HEAD]
            a, b = torch.randn(state.shape[0], dtype=torch.float64), torch.randn(state.shape[1], dtype=torch.float64)
            random = torch.outer(a/a.norm(), b/b.norm())
            _, transfer, source_gap = direction(source_cache, source_seed, index, positive, negative, source_native[0]['logits'])
            target_grad, local, target_gap = direction(target_cache, target_seed, index, positive, negative, target_logits)
            state_norm = float(state.norm())
            for dose in DOSES:
                for name, vec in (('transferred', transfer), ('local_gradient', local), ('random', random)):
                    cache = deepcopy(target_cache)
                    before = cache.layers[index].recurrent_states[0, HEAD].double().clone()
                    cache.layers[index].recurrent_states[0, HEAD].add_((vec*(dose*state_norm)).float())
                    delta = cache.layers[index].recurrent_states[0, HEAD].double()-before
                    edited = rollout(cache, target_seed)
                    logits = edited[0]['logits']
                    margin_change = float(logits[positive]-logits[negative])-base_margin
                    first_diff = next((i for i,(x,y) in enumerate(zip(target_native, edited, strict=False))
                                       if x['output']!=y['output']), None)
                    guard_modified = deepcopy(guard_cache)
                    guard_norm = float(guard_modified.layers[index].recurrent_states[0, HEAD].norm())
                    guard_modified.layers[index].recurrent_states[0, HEAD].add_((vec*(dose*guard_norm)).float())
                    guard_edited = rollout(guard_modified, guard_seed)
                    guard_a, guard_b = guard_native[0]['logits'].double(), guard_edited[0]['logits'].double()
                    rows.append({'case': case_index, 'layer': index, 'head': HEAD, 'arm': name, 'dose_fraction': dose,
                        'source_ids': source_ids[0].tolist(), 'target_ids': target_ids[0].tolist(),
                        'answer': answer, 'rival': rival, 'answer_id': positive, 'rival_id': negative,
                        'baseline_margin': base_margin, 'margin_change': margin_change,
                        'linear_margin_change': float((target_grad*delta).sum()),
                        'source_target_direction_cosine': float((transfer*local).sum()),
                        'state_norm': state_norm, 'stored_delta_norm': float(delta.norm()),
                        'baseline_top1': int(target_logits.argmax()), 'edited_top1': int(logits.argmax()),
                        'baseline_answer_top1': int(target_logits.argmax())==positive,
                        'edited_answer_top1': int(logits.argmax())==positive,
                        'any_divergence': first_diff is not None, 'first_divergence_step': first_diff,
                        'target_native_ids': [x['output'] for x in target_native], 'target_edited_ids': [x['output'] for x in edited],
                        'guard_baseline_top1': int(guard_a.argmax()), 'guard_edited_top1': int(guard_b.argmax()),
                        'guard_answer_logprob_change': float(guard_b.log_softmax(-1)[guard_answer]-guard_a.log_softmax(-1)[guard_answer]),
                        'guard_tv': float((guard_a.softmax(-1)-guard_b.softmax(-1)).abs().sum()/2),
                        'sham_exact': sham_exact, 'source_gradient_forward_gap': source_gap, 'target_gradient_forward_gap': target_gap})
            print(f'Fixed-objective pair {case_index+1}/{len(CASES)}, layer {index} complete', flush=True)
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model/gradient, float64 directions', 'cases': CASES, 'guard': GUARD,
            'guard_answer': GUARD_ANSWER, 'layers': LAYERS, 'head': HEAD, 'horizon': HORIZON,
            'doses': DOSES, 'seed': 98613, 'rows': rows,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
