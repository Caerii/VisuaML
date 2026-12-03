"""Test guard-gradient projection for fixed-objective recurrent direction transfer."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_fixed_objective_transfer import CASES, LAYERS, HEAD

GUARDS = (
    ('Fresh grass is usually', ' green', ' blue', 'fit'),
    ('On a clear day the sky is', ' blue', ' green', 'fit'),
    ('The color of a ripe banana is', ' yellow', ' green', 'heldout'),
    ('The number after four is', ' five', ' six', 'heldout'),
)
DOSE = .01


def run(checkpoint):
    torch.set_num_threads(4)
    torch.manual_seed(987613)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def single(s):
        ids = tok(s, add_special_tokens=False).input_ids
        if len(ids) != 1:
            raise ValueError(f'candidate is not one token: {s!r}: {ids}')
        return ids[0]

    @torch.no_grad()
    def prepare(text, suffixes):
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
        if ids.shape[1] < 2:
            raise ValueError('prompt too short')
        candidate_ids = [single(x) for x in suffixes]
        for suffix, candidate in zip(suffixes, candidate_ids, strict=True):
            if tok(text+suffix, add_special_tokens=False).input_ids != ids[0].tolist()+[candidate]:
                raise ValueError(f'candidate does not align with prompt: {text!r}, {suffix!r}')
        cache = model(input_ids=ids[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
        seed = int(ids[0, -1])
        logits = model(input_ids=torch.tensor([[seed]]), past_key_values=deepcopy(cache),
                       use_cache=True, logits_to_keep=1).logits[0, -1].float().clone()
        return {'text': text, 'ids': ids[0].tolist(), 'candidates': candidate_ids,
                'cache': cache, 'seed': seed, 'logits': logits}

    def gradient(item, index):
        cache = deepcopy(item['cache'])
        leaf = cache.layers[index].recurrent_states.detach().clone().requires_grad_(True)
        cache.layers[index].recurrent_states = leaf
        for layer in cache.layers:
            if hasattr(layer, 'update_recurrent_state'):
                layer.update_recurrent_state = lambda state, **kwargs: state
        pos, neg = item['candidates']
        with torch.enable_grad():
            logits = model(input_ids=torch.tensor([[item['seed']]]), past_key_values=cache,
                           use_cache=True, logits_to_keep=1).logits[0, -1]
            result = torch.autograd.grad(logits[pos]-logits[neg], leaf)[0][0, HEAD].detach().double()
        return result, float((logits.detach()-item['logits']).abs().max())

    @torch.no_grad()
    def evaluate(item, index, vec):
        cache = deepcopy(item['cache'])
        state = cache.layers[index].recurrent_states[0, HEAD]
        before, norm = state.double().clone(), float(state.norm())
        state.add_((vec*(DOSE*norm)).float())
        stored_norm = float((state.double()-before).norm())
        logits = model(input_ids=torch.tensor([[item['seed']]]), past_key_values=cache,
                       use_cache=True, logits_to_keep=1).logits[0, -1].double()
        baseline = item['logits'].double()
        pos, neg = item['candidates']
        return {'margin_change': float((logits[pos]-logits[neg])-(baseline[pos]-baseline[neg])),
                'tv': float((logits.softmax(-1)-baseline.softmax(-1)).abs().sum()/2),
                'baseline_top1': int(baseline.argmax()), 'edited_top1': int(logits.argmax()),
                'baseline_answer_top1': bool(baseline.argmax()==pos), 'edited_answer_top1': bool(logits.argmax()==pos),
                'answer_logprob_change': float(logits.log_softmax(-1)[pos]-baseline.log_softmax(-1)[pos]),
                'state_norm': norm, 'stored_delta_norm': stored_norm}

    guard_items = [prepare(text, (answer, rival)) for text,answer,rival,_ in GUARDS]
    guard_basis, guard_details = {}, []
    for index in LAYERS:
        grads, gaps = zip(*(gradient(item, index) for item in guard_items[:2]), strict=True)
        matrix = torch.stack([g.reshape(-1) for g in grads], dim=1)
        u, singular, _ = torch.linalg.svd(matrix, full_matrices=False)
        rank = int((singular > singular[0]*1e-10).sum()) if singular[0] > 0 else 0
        guard_basis[index] = u[:, :rank]
        guard_details.append({'layer': index, 'rank': rank, 'singular_values': singular.tolist(),
                              'gradient_forward_gaps': list(gaps)})

    rows = []
    for case_index, (source, target, answer, rival) in enumerate(CASES):
        source_item, target_item = prepare(source, (answer, rival)), prepare(target, (answer, rival))
        for index in LAYERS:
            source_grad, source_gap = gradient(source_item, index)
            u, _, vh = torch.linalg.svd(source_grad, full_matrices=False)
            raw = torch.outer(u[:, 0], vh[0])
            basis = guard_basis[index]
            projection = raw.reshape(-1)-basis@(basis.T@raw.reshape(-1))
            retained = float(projection.norm())
            if retained < 1e-10:
                raise RuntimeError('guard projection removed the entire source direction')
            protected = (projection/retained).reshape_as(raw)
            a = torch.randn(raw.shape[0], dtype=torch.float64)
            b = torch.randn(raw.shape[1], dtype=torch.float64)
            random = torch.outer(a/a.norm(), b/b.norm())
            zero = torch.zeros_like(raw)
            target_sham = evaluate(target_item, index, zero)
            guard_shams = [evaluate(item, index, zero) for item in guard_items]
            for name, vec in (('transferred', raw), ('projected', protected), ('random', random)):
                target_result = evaluate(target_item, index, vec)
                guard_results = [evaluate(item, index, vec) for item in guard_items]
                rows.append({'case': case_index, 'layer': index, 'arm': name, 'dose_fraction': DOSE,
                             'projection_retained_norm': retained, 'source_gradient_forward_gap': source_gap,
                             'target_ids': target_item['ids'], 'target': target_result, 'target_sham': target_sham,
                             'guard_sham_tvs': [x['tv'] for x in guard_shams],
                             'guards': [{'split': split, 'text': item['text'], **result}
                                        for item,result,(_,_,_,split) in zip(guard_items,guard_results,GUARDS,strict=True)]})
            print(f'Guarded transfer fact {case_index+1}/{len(CASES)}, layer {index} complete', flush=True)
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model/gradients; float64 projection/metrics',
            'cases': CASES, 'guards': GUARDS, 'layers': LAYERS, 'head': HEAD, 'dose': DOSE, 'seed': 987613,
            'guard_basis': guard_details, 'rows': rows,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'fixture_sha256': sha256(Path(__file__).with_name('bench_qwen35_fixed_objective_transfer.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
