"""Test matched-gain edits on held-out multi-token continuations."""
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


def run(checkpoint, prior_path):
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

    prior = json.loads(prior_path.read_text(encoding='utf-8'))
    references = (
        ('Water freezes at', ' zero degrees Celsius under normal pressure.'),
        ('The sky is blue because', ' air scatters shorter wavelengths of sunlight more strongly.'),
        ('To sort a list in Python, use', ' the sorted function or the list sort method.'),
        ('A rectangle has', ' four sides and four right angles.'),
    )
    guards = []
    for text, continuation in references:
        item = prepare(text, ())
        suffix = tok(continuation, add_special_tokens=False).input_ids
        if tok(text + continuation, add_special_tokens=False).input_ids != item['ids'] + suffix:
            raise ValueError(f'reference boundary misaligned: {text!r}')
        item['suffix'] = suffix
        guards.append(item)

    @torch.no_grad()
    def trajectory(item, index=None, direction=None, dose=0., forced=None):
        cache = deepcopy(item['cache'])
        if index is not None:
            state = cache.layers[index].recurrent_states[0, HEAD]
            state.add_((direction * (dose * float(state.norm()))).float())
        seed = item['seed']
        outputs, chosen = [], []
        for step in range(len(forced) if forced is not None else 8):
            logits = model(input_ids=torch.tensor([[seed]]), past_key_values=cache,
                           use_cache=True, logits_to_keep=1).logits[0,-1].double()
            outputs.append(logits.clone())
            seed = forced[step] if forced is not None else int(logits.argmax())
            chosen.append(seed)
        return outputs, chosen

    def metrics(base, edited, suffix):
        tv = [float((a.softmax(-1)-b.softmax(-1)).abs().sum()/2) for a,b in zip(base,edited,strict=True)]
        delta_nll = [float(a.log_softmax(-1)[t]-b.log_softmax(-1)[t])
                     for a,b,t in zip(base,edited,suffix,strict=True)]
        return {'token_tv': tv, 'mean_token_tv': sum(tv)/len(tv),
                'reference_token_nll_change': delta_nll, 'reference_total_nll_change': sum(delta_nll)}

    clean = []
    for item in guards:
        forced, _ = trajectory(item, forced=item['suffix'])
        _, generated = trajectory(item)
        clean.append((forced, generated))
    fit_items = [prepare(t,(a,b)) for t,a,b,_ in GUARDS[:8]]
    bases, basis_details = {}, []
    for index in LAYERS:
        gs, gaps = [], []
        for item in fit_items:
            top = torch.topk(item['logits'], TOP).indices.tolist()
            gradients_, gap = gradients(item,index,[(top[j],top[0]) for j in range(1,TOP)])
            gs.extend(gradients_); gaps.append(gap)
        matrix = torch.stack([g.reshape(-1) for g in gs],dim=1)
        u, singular, _ = torch.linalg.svd(matrix,full_matrices=False)
        rank = int((singular > singular[0]*1e-10).sum())
        bases[index] = u[:,:rank]
        basis_details.append({'layer':index,'rank':rank,'forward_gaps':gaps})
        print(f'Fit layer {index}',flush=True)
    rows = []
    for old in prior['rows']:
        if not old['matched']:
            continue
        case,index = old['case'],old['layer']
        source,target,answer,rival = CASES[case]
        source_item,target_item = prepare(source,(answer,rival)),prepare(target,(answer,rival))
        grad,gap = gradients(source_item,index,[tuple(source_item['candidates'])])
        u,_,vh = torch.linalg.svd(grad[0],full_matrices=False)
        raw = torch.outer(u[:,0],vh[0]); q = bases[index]
        projected = raw.reshape(-1)-q@(q.T@raw.reshape(-1))
        projected = (projected/projected.norm()).reshape_as(raw)
        target_p = evaluate(target_item,index,projected,DOSE)
        target_r = evaluate(target_item,index,raw,old['matched_raw_dose'])
        errors = [abs(target_p['margin_change']-old['target_projected']['margin_change']),
                  abs(target_r['margin_change']-old['target_matched_raw']['margin_change'])]
        if max(errors)>0.0001:
            raise RuntimeError(f'prior target did not reproduce: {case}, {index}, {errors}')
        results = []
        for item,(baseline,baseline_gen) in zip(guards,clean,strict=True):
            arm_results = {}
            for name,vec,dose in [('projected',projected,DOSE),('matched_raw',raw,old['matched_raw_dose']),('sham',raw,0.)]:
                scored,_ = trajectory(item,index,vec,dose,forced=item['suffix'])
                _,gen = trajectory(item,index,vec,dose)
                result = metrics(baseline,scored,item['suffix'])
                result.update({'generated_ids':gen,'generated_text':tok.decode(gen),
                               'same_greedy_tokens':sum(a==b for a,b in zip(gen,baseline_gen,strict=True)),
                               'identical_greedy':gen==baseline_gen})
                if name == 'sham' and (max(result['token_tv']) != 0 or gen != baseline_gen):
                    raise RuntimeError('sham trajectory differs from clean')
                arm_results[name]=result
            results.append({'prompt':item['text'],'reference_tokens':item['suffix'],
                            'baseline_generated_ids':baseline_gen,'baseline_generated_text':tok.decode(baseline_gen),
                            'arms':arm_results})
        rows.append({'case':case,'layer':index,'matched_raw_dose':old['matched_raw_dose'],
                     'target_reproduction_abs_errors':errors,'source_gradient_forward_gap':gap,'guards':results})
        print(f'Completed case {case}, layer {index}',flush=True)
    return {'checkpoint':str(checkpoint),'torch':torch.__version__,'transformers':transformers.__version__,
            'device':'cpu','references':references,'fit_guards':GUARDS[:8], 'basis_details':basis_details,
            'prior_sha256':sha256(prior_path.read_bytes()).hexdigest(),
            'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
            'fixture_sha256':sha256(Path(__file__).with_name('bench_qwen35_guard_coverage.py').read_bytes()).hexdigest(),
            'generation_tokens':8,'rows':rows}

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path); p.add_argument('prior',type=Path); p.add_argument('output',type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint,args.prior),indent=2)+'\n',encoding='utf-8')
