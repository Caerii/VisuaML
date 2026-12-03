"""Test whether more varied fit guards protect new held-out guard prompts."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_fixed_objective_transfer import CASES, LAYERS, HEAD
DOSE, TOP = .01, 5
GUARDS = (
    ('Fresh grass is usually', ' green', ' blue', 'fit'),
    ('On a clear day the sky is', ' blue', ' green', 'fit'),
    ('A ripe strawberry is usually', ' red', ' blue', 'fit'),
    ('The opposite of hot is', ' cold', ' warm', 'fit'),
    ('A dog is an', ' animal', ' object', 'fit'),
    ('The number after four is', ' five', ' six', 'fit'),
    ('Two plus two equals', ' four', ' five', 'fit'),
    ('A triangle has', ' three', ' four', 'fit'),
    ('A lemon is usually', ' yellow', ' green', 'heldout'),
    ('The opposite of night is', ' day', ' night', 'heldout'),
    ('The number after eight is', ' nine', ' ten', 'heldout'),
    ('Frozen water is called', ' ice', ' steam', 'heldout'),
)


def run(checkpoint):
    torch.set_num_threads(4)
    torch.manual_seed(88762)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, local_files_only=True).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def prepare(text, suffixes):
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
        candidates = []
        for suffix in suffixes:
            tokens = tok(suffix, add_special_tokens=False).input_ids
            if len(tokens)!=1 or tok(text+suffix, add_special_tokens=False).input_ids != ids[0].tolist()+tokens:
                raise ValueError(f'candidate misaligned: {text!r}, {suffix!r}')
            candidates.append(tokens[0])
        cache = model(input_ids=ids[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
        seed = int(ids[0, -1])
        logits = model(input_ids=torch.tensor([[seed]]), past_key_values=deepcopy(cache),
                       use_cache=True, logits_to_keep=1).logits[0, -1].float().clone()
        return {'text': text, 'ids': ids[0].tolist(), 'candidates': candidates,
                'cache': cache, 'seed': seed, 'logits': logits}

    def gradients(item, index, contrasts):
        cache = deepcopy(item['cache'])
        leaf = cache.layers[index].recurrent_states.detach().clone().requires_grad_(True)
        cache.layers[index].recurrent_states = leaf
        for layer in cache.layers:
            if hasattr(layer, 'update_recurrent_state'):
                layer.update_recurrent_state = lambda state, **kwargs: state
        with torch.enable_grad():
            logits = model(input_ids=torch.tensor([[item['seed']]]), past_key_values=cache,
                           use_cache=True, logits_to_keep=1).logits[0, -1]
            gradients_ = [torch.autograd.grad(logits[a]-logits[b], leaf, retain_graph=i<len(contrasts)-1)[0][0, HEAD].detach().double()
                          for i,(a,b) in enumerate(contrasts)]
        return gradients_, float((logits.detach()-item['logits']).abs().max())

    def basis(grads):
        matrix = torch.stack([g.reshape(-1) for g in grads], dim=1)
        u, s, _ = torch.linalg.svd(matrix, full_matrices=False)
        rank = int((s > s[0]*1e-10).sum()) if s[0]>0 else 0
        return u[:, :rank], s.tolist()

    @torch.no_grad()
    def evaluate(item, index, direction):
        cache = deepcopy(item['cache'])
        state = cache.layers[index].recurrent_states[0, HEAD]
        before, scale = state.double().clone(), float(state.norm())
        state.add_((direction*(DOSE*scale)).float())
        stored_norm = float((state.double()-before).norm())
        logits = model(input_ids=torch.tensor([[item['seed']]]), past_key_values=cache,
                       use_cache=True, logits_to_keep=1).logits[0, -1].double()
        baseline = item['logits'].double()
        pos, neg = item['candidates']
        return {'margin_change': float((logits[pos]-logits[neg])-(baseline[pos]-baseline[neg])),
                'tv': float((logits.softmax(-1)-baseline.softmax(-1)).abs().sum()/2),
                'baseline_top1': int(baseline.argmax()), 'edited_top1': int(logits.argmax()),
                'baseline_answer_top1': bool(baseline.argmax()==pos), 'edited_answer_top1': bool(logits.argmax()==pos),
                'state_norm': scale, 'stored_delta_norm': stored_norm}

    guards = [prepare(text, (answer,rival)) for text,answer,rival,_ in GUARDS]
    bases, details = {}, []
    for index in LAYERS:
        top_grads, gaps = [], []
        for item in guards:
            top = torch.topk(item['logits'], TOP).indices.tolist()
            contrasts = [(top[j], top[0]) for j in range(1,TOP)]
            all_grads, gap = gradients(item, index, contrasts)
            top_grads.append(all_grads); gaps.append(gap)
        fit2, s_fit2 = basis([g for group in top_grads[:2] for g in group])
        fit8, s_fit8 = basis([g for group in top_grads[:8] for g in group])
        oracle_rich, s_oracle = basis([g for group in top_grads for g in group])
        bases[index] = {'fit2_projection': fit2, 'fit8_projection': fit8, 'oracle_projection': oracle_rich}
        details.append({'layer': index, 'ranks': {k:v.shape[1] for k,v in bases[index].items()},
                        'singular_values': {'fit2': s_fit2, 'fit8': s_fit8, 'oracle': s_oracle},
                        'gradient_forward_gaps': gaps,
                        'guard_top5_ids': [torch.topk(item['logits'], TOP).indices.tolist() for item in guards]})
        print(f'Guard subspaces layer {index} complete', flush=True)

    rows = []
    for case_index,(source,target,answer,rival) in enumerate(CASES):
        source_item, target_item = prepare(source,(answer,rival)), prepare(target,(answer,rival))
        for index in LAYERS:
            g, forward_gap = gradients(source_item, index, [tuple(source_item['candidates'])])
            u, _, vh = torch.linalg.svd(g[0], full_matrices=False)
            raw = torch.outer(u[:,0], vh[0])
            directions, retained = {'transferred': raw}, {}
            for name, q in bases[index].items():
                projected = raw.reshape(-1)-q@(q.T@raw.reshape(-1))
                retained[name] = float(projected.norm())
                if retained[name]<1e-10:
                    raise RuntimeError('projection removed all of the source direction')
                directions[name] = (projected/retained[name]).reshape_as(raw)
            a, b = torch.randn(raw.shape[0], dtype=torch.float64), torch.randn(raw.shape[1], dtype=torch.float64)
            directions['random'] = torch.outer(a/a.norm(), b/b.norm())
            zero = torch.zeros_like(raw)
            target_sham = evaluate(target_item, index, zero)
            guard_shams = [evaluate(item,index,zero)['tv'] for item in guards]
            for name, vec in directions.items():
                rows.append({'case': case_index, 'layer': index, 'arm': name, 'retained_norm': retained.get(name,1.),
                             'source_gradient_forward_gap': forward_gap, 'target': evaluate(target_item,index,vec),
                             'target_sham': target_sham, 'guard_sham_tvs': guard_shams,
                             'guards': [{'split': split, 'text': item['text'], **evaluate(item,index,vec)}
                                        for item,(_,_,_,split) in zip(guards,GUARDS,strict=True)]})
            print(f'Guard coverage fact {case_index+1}/{len(CASES)}, layer {index} complete', flush=True)
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model/gradients; float64 projection/metrics',
            'cases': CASES, 'guards': GUARDS, 'layers': LAYERS, 'head': HEAD, 'dose': DOSE, 'top': TOP,
            'seed': 88762, 'bases': details, 'rows': rows,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'case_fixture_sha256': sha256(Path(__file__).with_name('bench_qwen35_fixed_objective_transfer.py').read_bytes()).hexdigest(),
            'fit_guard_count': 8, 'heldout_guard_count': 4}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
