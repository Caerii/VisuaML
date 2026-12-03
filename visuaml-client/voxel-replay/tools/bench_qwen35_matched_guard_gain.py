"""Compare guarded edits against target-gain-matched unprojected edits."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from bench_qwen35_guard_coverage import CASES, GUARDS, LAYERS, HEAD, DOSE, TOP

GRID = (0., .0025, .005, .0075, .01)
BISECT_STEPS, MATCH_TOLERANCE = 8, .01


def run(checkpoint):
    torch.set_num_threads(4)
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
            result = [torch.autograd.grad(logits[a]-logits[b], leaf, retain_graph=i<len(contrasts)-1)[0][0, HEAD].detach().double()
                      for i,(a,b) in enumerate(contrasts)]
        return result, float((logits.detach()-item['logits']).abs().max())

    @torch.no_grad()
    def evaluate(item, index, vec, dose):
        cache = deepcopy(item['cache'])
        state = cache.layers[index].recurrent_states[0, HEAD]
        before, norm = state.double().clone(), float(state.norm())
        state.add_((vec*(dose*norm)).float())
        logits = model(input_ids=torch.tensor([[item['seed']]]), past_key_values=cache,
                       use_cache=True, logits_to_keep=1).logits[0, -1].double()
        base = item['logits'].double()
        pos, neg = item['candidates']
        return {'margin_change': float((logits[pos]-logits[neg])-(base[pos]-base[neg])),
                'tv': float((logits.softmax(-1)-base.softmax(-1)).abs().sum()/2),
                'baseline_top1': int(base.argmax()), 'edited_top1': int(logits.argmax()),
                'baseline_answer_top1': bool(base.argmax()==pos), 'edited_answer_top1': bool(logits.argmax()==pos),
                'state_norm': norm, 'stored_delta_norm': float((state.double()-before).norm())}

    guard_items = [prepare(text, (answer,rival)) for text,answer,rival,_ in GUARDS]
    bases, basis_details = {}, []
    for index in LAYERS:
        t0 = perf_counter()
        all_gradients, gaps = [], []
        for item in guard_items[:8]:
            top = torch.topk(item['logits'], TOP).indices.tolist()
            grad, gap = gradients(item, index, [(top[j],top[0]) for j in range(1,TOP)])
            all_gradients.extend(grad); gaps.append(gap)
        matrix = torch.stack([g.reshape(-1) for g in all_gradients], dim=1)
        u, singular, _ = torch.linalg.svd(matrix, full_matrices=False)
        rank = int((singular>singular[0]*1e-10).sum()) if singular[0]>0 else 0
        bases[index] = u[:, :rank]
        basis_details.append({'layer': index, 'rank': rank, 'gradient_forward_gaps': gaps,
                              'fit_wall_seconds': perf_counter()-t0, 'gradient_vectors': len(all_gradients)})
        print(f'Matched gain guard fit layer {index} complete', flush=True)

    rows = []
    for case, (source,target,answer,rival) in enumerate(CASES):
        source_item, target_item = prepare(source,(answer,rival)), prepare(target,(answer,rival))
        for index in LAYERS:
            grad, source_gap = gradients(source_item,index,[tuple(source_item['candidates'])])
            u, _, vh = torch.linalg.svd(grad[0], full_matrices=False)
            raw = torch.outer(u[:,0], vh[0])
            q = bases[index]
            projected = raw.reshape(-1)-q@(q.T@raw.reshape(-1))
            retained = float(projected.norm())
            if retained < 1e-10:
                raise RuntimeError('guard projection removed source direction')
            projected = (projected/retained).reshape_as(raw)
            target_projected = evaluate(target_item,index,projected,DOSE)
            desired = target_projected['margin_change']
            t0 = perf_counter()
            samples = [(dose,evaluate(target_item,index,raw,dose)) for dose in GRID]
            # Find the earliest sampled sign change. This makes no global
            # monotonicity claim and never extrapolates beyond the 1% dose.
            brackets = [(a,b) for a,b in zip(samples,samples[1:])
                        if (a[1]['margin_change']-desired)*(b[1]['margin_change']-desired)<=0]
            if brackets:
                left,right = brackets[0]
                for _ in range(BISECT_STEPS):
                    mid = (left[0]+right[0])/2
                    val = (mid,evaluate(target_item,index,raw,mid))
                    samples.append(val)
                    if (left[1]['margin_change']-desired)*(val[1]['margin_change']-desired)<=0:
                        right = val
                    else:
                        left = val
            dose, target_raw = min(samples,key=lambda x:abs(x[1]['margin_change']-desired))
            error = abs(target_raw['margin_change']-desired)
            calibration_seconds = perf_counter()-t0
            heldout = guard_items[8:]
            projected_guards = [evaluate(item,index,projected,DOSE) for item in heldout]
            raw_guards = [evaluate(item,index,raw,dose) for item in heldout]
            target_sham = evaluate(target_item,index,raw,0.)
            guard_shams = [evaluate(item,index,raw,0.)['tv'] for item in heldout]
            rows.append({'case': case, 'layer': index, 'head': HEAD, 'projected_dose': DOSE,
                         'matched_raw_dose': dose, 'matched': error<=MATCH_TOLERANCE,
                         'target_gain_abs_error': error, 'bracket_found': bool(brackets),
                         'calibration_target_evaluations': len(samples), 'calibration_wall_seconds': calibration_seconds,
                         'samples': [{'dose':s, 'margin_change':v['margin_change']} for s,v in sorted(samples,key=lambda x:x[0])],
                         'source_gradient_forward_gap': source_gap, 'projection_retained_norm': retained,
                         'target_projected': target_projected, 'target_matched_raw': target_raw,
                         'target_sham': target_sham, 'guard_sham_tvs': guard_shams,
                         'guards': [{'text':item['text'], 'projected':p, 'matched_raw':r}
                                    for item,p,r in zip(heldout,projected_guards,raw_guards,strict=True)]})
            print(f'Matched-gain fact {case+1}/{len(CASES)}, layer {index}: matched={error<=MATCH_TOLERANCE}', flush=True)
    return {'checkpoint': str(checkpoint), 'torch': torch.__version__, 'transformers': transformers.__version__,
            'device': 'cpu', 'dtype': 'float32 model/gradients; float64 projection/metrics', 'cases': CASES,
            'guards': GUARDS, 'layers': LAYERS, 'head': HEAD, 'projected_dose': DOSE,
            'grid': GRID, 'bisection_steps': BISECT_STEPS, 'match_tolerance': MATCH_TOLERANCE,
            'basis_details': basis_details, 'rows': rows,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'fixture_sha256': sha256(Path(__file__).with_name('bench_qwen35_guard_coverage.py').read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf-8')
